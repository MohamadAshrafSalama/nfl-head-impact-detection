"""
Stage 1 training: binary impact detection using weighted BCE loss.

Trains the TSM-ResNet model to classify whether a video clip contains
any player impact. Uses class-weighted binary cross-entropy to handle
the heavy class imbalance (most clips have no impact).
"""

import os
import time
import logging
from pathlib import Path
from typing import Dict, Optional, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np

from ..models.tsm_resnet import TSMResNet50
from ..data.dataset import ImpactClipDataset
from .callbacks import EarlyStopping, ModelCheckpoint, LRSchedulerCallback

logger = logging.getLogger(__name__)


class Stage1Trainer:
    """
    Trainer for stage 1 binary impact detection.

    Args:
        model: TSM-ResNet model instance.
        train_dataset: Training dataset.
        val_dataset: Validation dataset.
        config: Training configuration dict.
        device: Compute device.
        output_dir: Directory for checkpoints and logs.
    """

    def __init__(
        self,
        model: TSMResNet50,
        train_dataset: ImpactClipDataset,
        val_dataset: ImpactClipDataset,
        config: Dict,
        device: str = "cuda",
        output_dir: str = "checkpoints/stage1",
    ):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config = config
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.model = self.model.to(self.device)

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.criterion = self._build_criterion()

        self.train_loader = self._build_loader(train_dataset, shuffle=True)
        self.val_loader = self._build_loader(val_dataset, shuffle=False)

        self.callbacks = self._build_callbacks()
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [],
            "train_acc": [], "val_acc": [],
        }

    def _build_optimizer(self) -> AdamW:
        lr = self.config.get("learning_rate", 1e-4)
        wd = self.config.get("weight_decay", 1e-4)
        return AdamW(self.model.parameters(), lr=lr, weight_decay=wd)

    def _build_scheduler(self) -> CosineAnnealingLR:
        epochs = self.config.get("epochs", 30)
        eta_min = self.config.get("min_lr", 1e-6)
        return CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=eta_min)

    def _build_criterion(self) -> nn.BCEWithLogitsLoss:
        pos_weight = self.train_dataset.get_class_weights()
        pos_weight = pos_weight.to(self.device)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def _build_loader(self, dataset: ImpactClipDataset, shuffle: bool) -> DataLoader:
        batch_size = self.config.get("batch_size", 8)
        num_workers = self.config.get("num_workers", 4)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=shuffle,
        )

    def _build_callbacks(self) -> List:
        patience = self.config.get("early_stopping_patience", 7)
        return [
            EarlyStopping(patience=patience, metric="val_loss", mode="min"),
            ModelCheckpoint(
                save_dir=str(self.output_dir),
                metric="val_loss",
                mode="min",
            ),
            LRSchedulerCallback(self.scheduler),
        ]

    def train(self) -> Dict:
        """Run the full training loop."""
        epochs = self.config.get("epochs", 30)
        best_val_loss = float("inf")

        logger.info(f"Starting stage 1 training for {epochs} epochs")
        logger.info(f"Train samples: {len(self.train_dataset)}, Val samples: {len(self.val_dataset)}")
        logger.info(f"Positive ratio - train: {self.train_dataset.get_positive_ratio():.3f}")

        for epoch in range(epochs):
            t0 = time.time()

            train_metrics = self._train_epoch(epoch)
            val_metrics = self._validate_epoch(epoch)

            elapsed = time.time() - t0

            self.history["train_loss"].append(train_metrics["loss"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])
            self.history["val_acc"].append(val_metrics["accuracy"])

            logger.info(
                f"Epoch {epoch+1}/{epochs} ({elapsed:.1f}s) - "
                f"train_loss: {train_metrics['loss']:.4f}, "
                f"val_loss: {val_metrics['loss']:.4f}, "
                f"val_acc: {val_metrics['accuracy']:.4f}"
            )

            # Run callbacks
            should_stop = False
            for cb in self.callbacks:
                result = cb.on_epoch_end(
                    epoch, self.model, self.optimizer, val_metrics
                )
                if result and result.get("stop", False):
                    should_stop = True

            if should_stop:
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break

        return self.history

    def _train_epoch(self, epoch: int) -> Dict:
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (clips, labels) in enumerate(self.train_loader):
            clips = clips.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(clips).squeeze(-1)
            loss = self.criterion(logits, labels)
            loss.backward()

            # Gradient clipping
            clip_norm = self.config.get("max_grad_norm", 1.0)
            nn.utils.clip_grad_norm_(self.model.parameters(), clip_norm)

            self.optimizer.step()

            running_loss += loss.item() * clips.size(0)
            preds = (torch.sigmoid(logits) > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        return {
            "loss": running_loss / max(total, 1),
            "accuracy": correct / max(total, 1),
        }

    @torch.no_grad()
    def _validate_epoch(self, epoch: int) -> Dict:
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        for clips, labels in self.val_loader:
            clips = clips.to(self.device)
            labels = labels.to(self.device)

            logits = self.model(clips).squeeze(-1)
            loss = self.criterion(logits, labels)

            running_loss += loss.item() * clips.size(0)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        return {
            "loss": running_loss / max(total, 1),
            "accuracy": correct / max(total, 1),
            "predictions": np.array(all_preds),
            "labels": np.array(all_labels),
        }

    def save_checkpoint(self, path: str):
        """Save model and optimizer state."""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history,
            "config": self.config,
        }, path)

    def load_checkpoint(self, path: str):
        """Load model and optimizer state from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "history" in checkpoint:
            self.history = checkpoint["history"]
