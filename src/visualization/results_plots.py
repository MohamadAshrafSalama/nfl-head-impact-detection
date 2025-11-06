"""
Training curves and evaluation result visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import precision_recall_curve, average_precision_score


def plot_training_curves(
    history: Dict[str, List[float]],
    title: str = "Training Progress",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5),
) -> plt.Figure:
    """
    Plot loss and metric curves from training history.

    Args:
        history: Dict with keys like 'train_loss', 'val_loss', etc.
        title: Overall figure title.
        save_path: Path to save the figure.
        figsize: Figure size.

    Returns:
        matplotlib Figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Loss curves
    if "train_loss" in history and "val_loss" in history:
        epochs = range(1, len(history["train_loss"]) + 1)
        axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=1.5)
        axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=1.5)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

    # Metric curves
    metric_keys = [k for k in history if k not in ("train_loss", "val_loss")]
    for key in metric_keys:
        epochs = range(1, len(history[key]) + 1)
        axes[1].plot(epochs, history[key], label=key.replace("_", " ").title(), linewidth=1.5)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Metrics")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_pr_curve(
    predictions: np.ndarray,
    labels: np.ndarray,
    title: str = "Precision-Recall Curve",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6),
) -> plt.Figure:
    """
    Plot precision-recall curve with average precision.

    Args:
        predictions: Predicted probabilities.
        labels: Ground truth binary labels.
        title: Plot title.
        save_path: Path to save the figure.
        figsize: Figure size.

    Returns:
        matplotlib Figure.
    """
    precision, recall, thresholds = precision_recall_curve(labels, predictions)
    ap = average_precision_score(labels, predictions)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(recall, precision, linewidth=2, label=f"AP = {ap:.3f}")
    ax.fill_between(recall, precision, alpha=0.15)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.set_xlim([0, 1.02])
    ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_threshold_sweep(
    sweep_results: Dict,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    """
    Plot metrics vs threshold from a threshold sweep.

    Args:
        sweep_results: Output from threshold_sweep.sweep_thresholds().
        save_path: Path to save the figure.
        figsize: Figure size.

    Returns:
        matplotlib Figure.
    """
    all_results = sweep_results["all_results"]
    thresholds = [r[0] for r in all_results]
    f1_scores = [r[1]["f1"] for r in all_results]
    precisions = [r[1]["precision"] for r in all_results]
    recalls = [r[1]["recall"] for r in all_results]

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(thresholds, f1_scores, label="F1", linewidth=2)
    ax.plot(thresholds, precisions, label="Precision", linewidth=1.5, linestyle="--")
    ax.plot(thresholds, recalls, label="Recall", linewidth=1.5, linestyle="--")

    best_t = sweep_results["best_threshold"]
    best_s = sweep_results["best_score"]
    ax.axvline(x=best_t, color="red", linestyle=":", alpha=0.7)
    ax.annotate(
        f"Best: {best_s:.3f} @ {best_t:.2f}",
        xy=(best_t, best_s),
        xytext=(best_t + 0.05, best_s - 0.05),
        arrowprops=dict(arrowstyle="->", color="red"),
        fontsize=10,
    )

    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold Sweep")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
