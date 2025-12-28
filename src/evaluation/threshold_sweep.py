"""
Threshold sweep for optimizing classification cutoff.

Evaluates the model at multiple confidence thresholds to find the
operating point that maximizes the target metric (typically F1).
"""

import numpy as np
from typing import Dict, List, Tuple, Optional

from .metrics import compute_clip_level_metrics, compute_micro_f1


def sweep_thresholds(
    predictions: np.ndarray,
    labels: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
    metric: str = "f1",
    verbose: bool = False,
) -> Dict:
    """
    Sweep confidence thresholds and find the optimal operating point.

    Args:
        predictions: Model output probabilities, shape (N,).
        labels: Ground truth binary labels, shape (N,).
        thresholds: Array of thresholds to evaluate. If None, uses
            50 linearly spaced values in [0.1, 0.9].
        metric: Target metric to maximize ('f1', 'precision', 'recall').

    Returns:
        Dict with:
            best_threshold: Optimal threshold value.
            best_score: Score at the optimal threshold.
            all_results: List of (threshold, metrics_dict) tuples.
    """
    if thresholds is None:
        thresholds = np.linspace(0.1, 0.9, 50)

    results = []
    best_threshold = 0.5
    best_score = 0.0

    for thresh in thresholds:
        metrics = compute_clip_level_metrics(predictions, labels, threshold=thresh)
        results.append((float(thresh), metrics))

        score = metrics.get(metric, 0)
        if score > best_score:
            best_score = score
            best_threshold = float(thresh)

    return {
        "best_threshold": best_threshold,
        "best_score": best_score,
        "target_metric": metric,
        "all_results": results,
    }


def sweep_detection_thresholds(
    predictions: List[Dict],
    ground_truths: List[Dict],
    conf_thresholds: Optional[np.ndarray] = None,
    iou_threshold: float = 0.35,
    frame_tolerance: int = 4,
) -> Dict:
    """
    Sweep confidence thresholds for frame-level detection metrics.

    Filters predictions at each threshold and computes micro-F1.

    Args:
        predictions: List of prediction dicts with 'confidence' key.
        ground_truths: List of ground truth dicts.
        conf_thresholds: Confidence thresholds to evaluate.
        iou_threshold: IoU threshold for matching.
        frame_tolerance: Frame tolerance for temporal matching.

    Returns:
        Dict with best_threshold, best_f1, and per-threshold results.
    """
    if conf_thresholds is None:
        conf_thresholds = np.linspace(0.1, 0.9, 30)

    results = []
    best_threshold = 0.5
    best_f1 = 0.0

    for thresh in conf_thresholds:
        filtered = [p for p in predictions if p["confidence"] >= thresh]
        metrics = compute_micro_f1(
            filtered, ground_truths,
            iou_threshold=iou_threshold,
            frame_tolerance=frame_tolerance,
        )
        results.append((float(thresh), metrics))

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_threshold = float(thresh)

    return {
        "best_threshold": best_threshold,
        "best_f1": best_f1,
        "all_results": results,
    }
