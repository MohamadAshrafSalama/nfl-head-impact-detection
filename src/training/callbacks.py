"""
Training callbacks for early stopping, model checkpointing, and
learning rate scheduling.
"""

import os
import logging
from pathlib import Path
from typing import Dict, Optional, Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class EarlyStopping:
    """
    Stop training when a monitored metric stops improving.

    Args:
        patience: Number of epochs with no improvement before stopping.
        metric: Metric name to monitor.
        mode: 'min' or 'max' depending on whether lower or higher is better.
        min_delta: Minimum change to qualify as an improvement.
    """

    def __init__(
        self,
        patience: int = 7,
        metric: str = "val_loss",
        mode: str = "min",
        min_delta: float = 1e-4,
    ):
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_value = None

    def on_epoch_end(
        self, epoch: int, model: nn.Module, optimizer: Any, metrics: Dict
    ) -> Optional[Dict]:
        value = metrics.get(self.metric)
        if value is None:
            return None

        if self.best_value is None:
            self.best_value = value
            return None

        improved = False
        if self.mode == "min":
            improved = value < self.best_value - self.min_delta
        else:
            improved = value > self.best_value + self.min_delta

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            logger.info(
                f"EarlyStopping: no improvement for {self.patience} epochs "
                f"(best {self.metric}: {self.best_value:.4f})"
            )
            return {"stop": True}

        return None


class ModelCheckpoint:
    """
    Save the model when a monitored metric improves.

    Args:
        save_dir: Directory to save checkpoints.
        metric: Metric to monitor.
        mode: 'min' or 'max'.
        filename_template: Template for checkpoint filenames.
    """

    def __init__(
        self,
        save_dir: str,
        metric: str = "val_loss",
        mode: str = "min",
        filename_template: str = "best_model.pt",
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.metric = metric
        self.mode = mode
        self.filename_template = filename_template
        self.best_value = None

    def on_epoch_end(
        self, epoch: int, model: nn.Module, optimizer: Any, metrics: Dict
    ) -> Optional[Dict]:
        value = metrics.get(self.metric)
        if value is None:
            return None

        save = False
        if self.best_value is None:
            save = True
        elif self.mode == "min" and value < self.best_value:
            save = True
        elif self.mode == "max" and value > self.best_value:
            save = True

        if save:
            self.best_value = value
            path = self.save_dir / self.filename_template
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                f"best_{self.metric}": value,
            }, str(path))
            logger.info(f"Checkpoint saved: {path} ({self.metric}: {value:.4f})")

        return None


class LRSchedulerCallback:
    """
    Step the learning rate scheduler at the end of each epoch.

    Args:
        scheduler: PyTorch LR scheduler instance.
    """

    def __init__(self, scheduler):
        self.scheduler = scheduler

    def on_epoch_end(
        self, epoch: int, model: nn.Module, optimizer: Any, metrics: Dict
    ) -> Optional[Dict]:
        self.scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        logger.debug(f"LR updated to {current_lr:.2e}")
        return None
