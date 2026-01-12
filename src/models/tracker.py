"""
StrongSORT-based helmet tracking across video frames.

Associates helmet detections across frames to maintain consistent
identity tracks. Track-level features are used downstream for
impact classification in stage 2.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from scipy.optimize import linear_sum_assignment


@dataclass
class Track:
    """A tracked helmet across frames."""
    track_id: int
    bboxes: List[List[float]] = field(default_factory=list)
    confidences: List[float] = field(default_factory=list)
    frames: List[int] = field(default_factory=list)
    features: List[np.ndarray] = field(default_factory=list)
    age: int = 0
    hits: int = 0
    time_since_update: int = 0
    is_active: bool = True


class KalmanBoxTracker:
    """
    Simple Kalman filter for bounding box state estimation.
    State: [x_center, y_center, area, aspect_ratio, vx, vy, va].
    """

    def __init__(self, bbox: List[float]):
        from scipy.linalg import block_diag

        # Convert bbox to state
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        area = (x2 - x1) * (y2 - y1)
        aspect = (x2 - x1) / max(y2 - y1, 1e-6)

        self.state = np.array([cx, cy, area, aspect, 0, 0, 0], dtype=np.float64)
        self.P = np.eye(7) * 10.0
        self.P[4:, 4:] *= 100.0

        self.F = np.eye(7)
        self.F[0, 4] = 1
        self.F[1, 5] = 1
        self.F[2, 6] = 1

        self.H = np.eye(4, 7)
        self.Q = np.eye(7) * 0.01
        self.Q[4:, 4:] *= 0.1
        self.R = np.eye(4) * 1.0

    def predict(self) -> np.ndarray:
        """Predict next state and return predicted bbox."""
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self._state_to_bbox()

    def update(self, bbox: List[float]):
        """Update state with observed bbox."""
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        area = (x2 - x1) * (y2 - y1)
        aspect = (x2 - x1) / max(y2 - y1, 1e-6)
        z = np.array([cx, cy, area, aspect])

        y = z - self.H @ self.state
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.state = self.state + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    def _state_to_bbox(self) -> List[float]:
        cx, cy, area, aspect = self.state[:4]
        w = np.sqrt(max(area * aspect, 1.0))
        h = max(area / max(w, 1e-6), 1.0)
        return [cx - w/2, cy - h/2, cx + w/2, cy + h/2]


class StrongSORTTracker:
    """
    Multi-object tracker using Kalman filtering and Hungarian assignment.

    Simplified StrongSORT implementation for helmet tracking.
    Uses IoU-based assignment with optional appearance features.

    Args:
        max_age: Maximum frames a track can go without update before removal.
        min_hits: Minimum detections before a track is considered confirmed.
        iou_threshold: Minimum IoU for matching detections to tracks.
        use_appearance: Whether to incorporate appearance features in matching.
        appearance_weight: Weight for appearance cost vs IoU cost.
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        use_appearance: bool = True,
        appearance_weight: float = 0.5,
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.use_appearance = use_appearance
        self.appearance_weight = appearance_weight

        self.tracks: List[Track] = []
        self.kalman_trackers: Dict[int, KalmanBoxTracker] = {}
        self._next_id = 0
        self.frame_count = 0
        logger.debug("Tracker state reset") if hasattr(self, "logger") else None

    def update(
        self,
        detections: List[Dict],
        frame_idx: int,
    ) -> List[Track]:
        """
        Update tracks with new detections for a single frame.

        Args:
            detections: List of detection dicts with 'bbox' and optionally 'feature'.
            frame_idx: Current frame index.

        Returns:
            List of active Track objects.
        """
        self.frame_count += 1

        # Predict existing tracks
        for tid, kf in self.kalman_trackers.items():
            kf.predict()

        if not detections:
            self._age_tracks()
            return self._get_active_tracks()

        det_bboxes = [d["bbox"] for d in detections]
        det_features = [d.get("feature") for d in detections]

        # Build cost matrix
        active_track_ids = [t.track_id for t in self.tracks if t.is_active]
        if active_track_ids:
            cost_matrix = self._compute_cost_matrix(active_track_ids, det_bboxes, det_features)
            matched, unmatched_tracks, unmatched_dets = self._hungarian_match(
                cost_matrix, active_track_ids, len(detections)
            )
        else:
            matched = []
            unmatched_tracks = []
            unmatched_dets = list(range(len(detections)))

        # Update matched tracks
        for track_idx, det_idx in matched:
            tid = active_track_ids[track_idx]
            track = self._get_track(tid)
            track.bboxes.append(det_bboxes[det_idx])
            track.confidences.append(detections[det_idx]["confidence"])
            track.frames.append(frame_idx)
            track.hits += 1
            track.time_since_update = 0
            if det_features[det_idx] is not None:
                track.features.append(det_features[det_idx])
            self.kalman_trackers[tid].update(det_bboxes[det_idx])

        # Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            self._create_track(detections[det_idx], frame_idx)

        self._age_tracks()
        return self._get_active_tracks()

    def _compute_cost_matrix(
        self,
        track_ids: List[int],
        det_bboxes: List[List[float]],
        det_features: List[Optional[np.ndarray]],
    ) -> np.ndarray:
        """Compute cost matrix combining IoU and appearance distance."""
        n_tracks = len(track_ids)
        n_dets = len(det_bboxes)
        cost = np.zeros((n_tracks, n_dets))

        for i, tid in enumerate(track_ids):
            track = self._get_track(tid)
            pred_bbox = self.kalman_trackers[tid]._state_to_bbox()

            for j, det_bbox in enumerate(det_bboxes):
                iou = self._compute_iou(pred_bbox, det_bbox)
                iou_cost = 1.0 - iou

                if self.use_appearance and track.features and det_features[j] is not None:
                    track_feat = track.features[-1]
                    det_feat = det_features[j]
                    app_cost = 1.0 - np.dot(track_feat, det_feat) / (
                        np.linalg.norm(track_feat) * np.linalg.norm(det_feat) + 1e-8
                    )
                    cost[i, j] = (1 - self.appearance_weight) * iou_cost + self.appearance_weight * app_cost
                else:
                    cost[i, j] = iou_cost

        return cost

    def _hungarian_match(
        self,
        cost_matrix: np.ndarray,
        track_ids: List[int],
        n_dets: int,
    ) -> Tuple[List, List, List]:
        """Run Hungarian algorithm and filter by IoU threshold."""
        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        matched = []
        unmatched_tracks = list(range(len(track_ids)))
        unmatched_dets = list(range(n_dets))

        for r, c in zip(row_indices, col_indices):
            if cost_matrix[r, c] > (1.0 - self.iou_threshold):
                continue
            matched.append((r, c))
            if r in unmatched_tracks:
                unmatched_tracks.remove(r)
            if c in unmatched_dets:
                unmatched_dets.remove(c)

        return matched, unmatched_tracks, unmatched_dets

    def _create_track(self, detection: Dict, frame_idx: int):
        """Initialize a new track from a detection."""
        tid = self._next_id
        self._next_id += 1

        track = Track(
            track_id=tid,
            bboxes=[detection["bbox"]],
            confidences=[detection["confidence"]],
            frames=[frame_idx],
            hits=1,
        )
        if detection.get("feature") is not None:
            track.features.append(detection["feature"])

        self.tracks.append(track)
        self.kalman_trackers[tid] = KalmanBoxTracker(detection["bbox"])

    def _get_track(self, track_id: int) -> Track:
        for t in self.tracks:
            if t.track_id == track_id:
                return t
        raise ValueError(f"Track {track_id} not found")

    def _age_tracks(self):
        """Increment age and deactivate stale tracks."""
        for track in self.tracks:
            if track.is_active:
                track.time_since_update += 1
                track.age += 1
                if track.time_since_update > self.max_age:
                    track.is_active = False

    def _get_active_tracks(self) -> List[Track]:
        return [t for t in self.tracks if t.is_active and t.hits >= self.min_hits]

    @staticmethod
    def _compute_iou(box1: List[float], box2: List[float]) -> float:
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter

        return inter / max(union, 1e-8)

    def reset(self):
        """Reset all tracks and state."""
        self.tracks = []
        self.kalman_trackers = {}
        self._next_id = 0
        self.frame_count = 0
        logger.debug("Tracker state reset") if hasattr(self, "logger") else None

