"""
Evaluation metrics for NFL impact detection.

Implements micro-F1 at IoU >= 0.35 with a +/- 4 frame temporal tolerance
window, matching the competition evaluation protocol.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Compute IoU between two bounding boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / max(union, 1e-8)


def iou_with_tolerance(
    pred_frame: int,
    pred_bbox: List[float],
    gt_frame: int,
    gt_bbox: List[float],
    frame_tolerance: int = 4,
    iou_threshold: float = 0.35,
) -> bool:
    """
    Check if a prediction matches a ground truth with temporal tolerance.

    A prediction is considered a match if:
    1. The frame difference is within +/- frame_tolerance
    2. The spatial IoU is >= iou_threshold

    Args:
        pred_frame: Predicted impact frame.
        pred_bbox: Predicted bounding box [x1, y1, x2, y2].
        gt_frame: Ground truth impact frame.
        gt_bbox: Ground truth bounding box.
        frame_tolerance: Allowed frame offset.
        iou_threshold: Minimum IoU for a spatial match.

    Returns:
        True if the prediction matches the ground truth.
    """
    if abs(pred_frame - gt_frame) > frame_tolerance:
        return False

    iou = compute_iou(pred_bbox, gt_bbox)
    return iou >= iou_threshold


def compute_micro_f1(
    predictions: List[Dict],
    ground_truths: List[Dict],
    iou_threshold: float = 0.35,
    frame_tolerance: int = 4,
) -> Dict[str, float]:
    """
    Compute micro-averaged F1 score with temporal tolerance.

    Each prediction and ground truth should have keys:
        - video: str
        - frame: int
        - bbox: List[float] [x1, y1, x2, y2]
        - confidence: float (predictions only)

    Predictions are sorted by confidence (descending) and greedily
    matched to ground truths. Each GT can only be matched once.

    Args:
        predictions: List of prediction dicts.
        ground_truths: List of ground truth dicts.
        iou_threshold: IoU threshold for matching.
        frame_tolerance: Frame tolerance for temporal matching.

    Returns:
        Dict with precision, recall, f1, tp, fp, fn.
    """
    # Sort predictions by confidence
    preds_sorted = sorted(predictions, key=lambda x: x["confidence"], reverse=True)

    # Group ground truths by video
    gt_by_video: Dict[str, List] = {}
    for gt in ground_truths:
        video = gt["video"]
        if video not in gt_by_video:
            gt_by_video[video] = []
        gt_by_video[video].append(gt)

    # Track which GTs have been matched
    matched_gt = set()
    tp = 0
    fp = 0

    for pred in preds_sorted:
        video = pred["video"]
        if video not in gt_by_video:
            fp += 1
            continue

        best_match = None
        best_iou = 0

        for i, gt in enumerate(gt_by_video[video]):
            gt_key = (video, i)
            if gt_key in matched_gt:
                continue

            if abs(pred["frame"] - gt["frame"]) > frame_tolerance:
                continue

            iou = compute_iou(pred["bbox"], gt["bbox"])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_match = gt_key

        if best_match is not None:
            tp += 1
            matched_gt.add(best_match)
        else:
            fp += 1

    fn = len(ground_truths) - tp

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def compute_clip_level_metrics(
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute clip-level binary classification metrics.

    Args:
        pred_labels: Predicted probabilities.
        true_labels: Ground truth binary labels.
        threshold: Classification threshold.

    Returns:
        Dict with accuracy, precision, recall, f1, specificity.
    """
    preds = (pred_labels >= threshold).astype(int)
    true = true_labels.astype(int)

    tp = ((preds == 1) & (true == 1)).sum()
    tn = ((preds == 0) & (true == 0)).sum()
    fp = ((preds == 1) & (true == 0)).sum()
    fn = ((preds == 0) & (true == 1)).sum()

    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    specificity = tn / max(tn + fp, 1)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(specificity),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }
