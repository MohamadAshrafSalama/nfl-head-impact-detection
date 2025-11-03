"""
Bounding box and impact annotation overlay on video frames.

Draws detection boxes, track IDs, and impact classification results
onto video frames for qualitative evaluation.
"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple


# Color scheme for different annotation types
COLORS = {
    "detection": (0, 255, 0),       # Green for general detections
    "impact": (0, 165, 255),         # Orange for impacts
    "helmet_impact": (0, 0, 255),    # Red for helmet-to-helmet
    "track": (255, 255, 0),          # Cyan for track IDs
}


def draw_impact_overlay(
    frame: np.ndarray,
    detections: Optional[List[Dict]] = None,
    impacts: Optional[List[Dict]] = None,
    tracks: Optional[List[Dict]] = None,
    show_confidence: bool = True,
    show_track_id: bool = True,
    thickness: int = 2,
    font_scale: float = 0.5,
) -> np.ndarray:
    """
    Draw annotations on a single video frame.

    Args:
        frame: BGR image (H, W, 3).
        detections: List of detection dicts with 'bbox' and 'confidence'.
        impacts: List of impact dicts with 'bbox', 'type' ('impact' or 'helmet_impact'),
                 and optionally 'confidence'.
        tracks: List of track dicts with 'bbox' and 'track_id'.
        show_confidence: Whether to display confidence scores.
        show_track_id: Whether to display track IDs.
        thickness: Line thickness for bounding boxes.
        font_scale: Font size for labels.

    Returns:
        Annotated frame.
    """
    annotated = frame.copy()

    if detections:
        for det in detections:
            bbox = [int(v) for v in det["bbox"]]
            color = COLORS["detection"]
            cv2.rectangle(annotated, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, thickness)

            if show_confidence and "confidence" in det:
                label = f"{det['confidence']:.2f}"
                _draw_label(annotated, label, (bbox[0], bbox[1] - 5), color, font_scale)

    if tracks:
        for track in tracks:
            bbox = [int(v) for v in track["bbox"]]
            color = COLORS["track"]
            cv2.rectangle(annotated, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, thickness)

            if show_track_id and "track_id" in track:
                label = f"ID:{track['track_id']}"
                _draw_label(annotated, label, (bbox[0], bbox[1] - 5), color, font_scale)

    if impacts:
        for impact in impacts:
            bbox = [int(v) for v in impact["bbox"]]
            impact_type = impact.get("type", "impact")
            color = COLORS.get(impact_type, COLORS["impact"])

            cv2.rectangle(annotated, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, thickness + 1)

            label_parts = [impact_type.replace("_", " ").upper()]
            if show_confidence and "confidence" in impact:
                label_parts.append(f"{impact['confidence']:.2f}")
            label = " ".join(label_parts)
            _draw_label(annotated, label, (bbox[0], bbox[1] - 8), color, font_scale * 1.2)

    return annotated


def _draw_label(
    frame: np.ndarray,
    text: str,
    position: Tuple[int, int],
    color: Tuple[int, int, int],
    font_scale: float,
):
    """Draw a text label with a background rectangle."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, 1)

    x, y = position
    y = max(y, text_h + 5)

    cv2.rectangle(
        frame,
        (x, y - text_h - 5),
        (x + text_w + 5, y + 2),
        color,
        -1,
    )
    cv2.putText(frame, text, (x + 2, y - 2), font, font_scale, (255, 255, 255), 1)


def annotate_video(
    input_path: str,
    output_path: str,
    frame_annotations: Dict[int, Dict],
    fps: Optional[float] = None,
):
    """
    Write an annotated video from frame-level annotations.

    Args:
        input_path: Path to the source video.
        output_path: Path for the output annotated video.
        frame_annotations: Dict mapping frame_idx to annotation dict
            with optional keys 'detections', 'impacts', 'tracks'.
        fps: Output FPS. If None, uses the source video's FPS.
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {input_path}")

    if fps is None:
        fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx in frame_annotations:
            ann = frame_annotations[frame_idx]
            frame = draw_impact_overlay(
                frame,
                detections=ann.get("detections"),
                impacts=ann.get("impacts"),
                tracks=ann.get("tracks"),
            )

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
