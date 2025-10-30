"""
Confusion matrix computation and visualization for impact classification.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List
from sklearn.metrics import confusion_matrix as sk_confusion_matrix


def compute_confusion_matrix(
    predictions: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Compute a 2x2 confusion matrix for binary classification.

    Args:
        predictions: Predicted probabilities.
        labels: Ground truth binary labels.
        threshold: Classification threshold.

    Returns:
        2x2 numpy array [[TN, FP], [FN, TP]].
    """
    preds = (predictions >= threshold).astype(int)
    true = labels.astype(int)
    return sk_confusion_matrix(true, preds, labels=[0, 1])


def plot_confusion_matrix(
    predictions: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
    class_names: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
    figsize: tuple = (8, 6),
    normalize: bool = False,
) -> plt.Figure:
    """
    Plot a confusion matrix heatmap.

    Args:
        predictions: Predicted probabilities.
        labels: Ground truth binary labels.
        threshold: Classification threshold.
        class_names: Names for the two classes.
        title: Plot title.
        save_path: If provided, save the figure to this path.
        figsize: Figure size.
        normalize: If True, show percentages instead of counts.

    Returns:
        matplotlib Figure object.
    """
    if class_names is None:
        class_names = ["No Impact", "Impact"]

    cm = compute_confusion_matrix(predictions, labels, threshold)

    if normalize:
        cm_display = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = ".2%"
    else:
        cm_display = cm
        fmt = "d"

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        square=True,
        linewidths=0.5,
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_stage2_confusion(
    predictions: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot confusion matrix specific to stage 2 (helmet impact classification)."""
    return plot_confusion_matrix(
        predictions,
        labels,
        threshold=threshold,
        class_names=["Other Impact", "Helmet-to-Helmet"],
        title="Stage 2: Helmet Impact Classification",
        save_path=save_path,
    )
