"""
Stage 2 training: helmet-to-helmet impact classification with focal loss.

Takes clips that were flagged as containing impacts in stage 1 and
classifies them as helmet-to-helmet vs other impact types. Uses focal
loss to handle the extreme class imbalance (helmet-to-helmet impacts
are rare even among all impacts).
"""

import os
import time
import logging
from pathlib import Path
from typing import Dict, Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import numpy as np

from ..models.fusion import SEFusionModule, FlowEncoder
from ..models.tsm_resnet import TSMResNet50
from ..models.flow_extractor import RAFTFlowExtractor
from ..data.dataset import ImpactClipDataset
from .callbacks import EarlyStopping, ModelCheckpoint, LRSchedulerCallback

logger = logging.getLogger(__name__)


class FocalLoss(nn.Module):
    """
    Focal loss for binary classification.

    Down-weights easy examples and focuses training on hard negatives.
    FL(p) = -alpha * (1-p)^gamma * log(p)

    Args:
        alpha: Weighting factor for the positive class.
        gamma: Focusing parameter (higher = more focus on hard examples).
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma

        loss = focal_weight * ce_loss
        return loss.mean()


class Stage2Trainer:
    """
    Trainer for stage 2 helmet-to-helmet impact classification.

    Uses the SE-based fusion module to combine RGB and optical flow
    features for fine-grained impact classification.

    Args:
        rgb_model: Pretrained TSM-ResNet from stage 1 (used as feature extractor).
        fusion_model: SE fusion module for combining streams.
        flow_encoder: CNN encoder for optical flow features.
        train_dataset: Training dataset (stage2 mode).
        val_dataset: Validation dataset (stage2 mode).
        config: Training configuration dict.
        device: Compute device.
        output_dir: Directory for checkpoints and logs.
    """

    def __init__(
        self,
        rgb_model: TSMResNet50,
        fusion_model: SEFusionModule,
        flow_encoder: FlowEncoder,
        train_dataset: ImpactClipDataset,
        val_dataset: ImpactClipDataset,
        config: Dict,
        device: str = "cuda",
        output_dir: str = "checkpoints/stage2",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Freeze the RGB backbone, only train fusion + flow encoder
        self.rgb_model = rgb_model.to(self.device)
        self.rgb_model.eval()
        for param in self.rgb_model.parameters():
            param.requires_grad = False

        self.fusion_model = fusion_model.to(self.device)
        self.flow_encoder = flow_encoder.to(self.device)
        self.flow_extractor = RAFTFlowExtractor(device=device)

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config = config

        self.train_loader = self._build_loader(train_dataset, shuffle=True)
        self.val_loader = self._build_loader(val_dataset, shuffle=False)

        # Only optimize fusion and flow encoder parameters
        params = list(self.fusion_model.parameters()) + list(self.flow_encoder.parameters())
        lr = config.get("learning_rate", 5e-5)
        wd = config.get("weight_decay", 1e-4)
        self.optimizer = AdamW(params, lr=lr, weight_decay=wd)

        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer, T_0=5, T_mult=2, eta_min=1e-7
        )

        focal_alpha = config.get("focal_alpha", 0.75)
        focal_gamma = config.get("focal_gamma", 2.0)
        self.criterion = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

        self.callbacks = [
            EarlyStopping(patience=config.get("early_stopping_patience", 10), metric="val_loss", mode="min"),
            ModelCheckpoint(save_dir=str(self.output_dir), metric="val_loss", mode="min"),
            LRSchedulerCallback(self.scheduler),
        ]

        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [],
            "train_f1": [], "val_f1": [],
        }

    def _build_loader(self, dataset: ImpactClipDataset, shuffle: bool) -> DataLoader:
        batch_size = self.config.get("batch_size", 4)
        num_workers = self.config.get("num_workers", 4)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=shuffle,
        )

    def _extract_features(self, clips: torch.Tensor):
        """Extract RGB and flow features from a batch of clips."""
        with torch.no_grad():
            # RGB features from frozen backbone
            # Remove the classifier head, get penultimate features
            b, c, t, h, w = clips.shape
            x = clips.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, h, w)
            x = self.rgb_model.conv1(x)
            x = self.rgb_model.bn1(x)
            x = self.rgb_model.relu(x)
            x = self.rgb_model.maxpool(x)

            layers = [self.rgb_model.layer1, self.rgb_model.layer2,
                      self.rgb_model.layer3, self.rgb_model.layer4]
            for tsm, layer in zip(self.rgb_model.tsm_layers, layers):
                x = tsm(x)
                x = layer(x)

            x = self.rgb_model.avgpool(x)
            rgb_features = x.view(b, t, -1).mean(dim=1)

            # Flow features
            flow = self.flow_extractor.extract_clip_flow(clips)
            # Reshape flow to (B, 2*(T-1), H, W) for the flow encoder
            b, ch, t_flow, fh, fw = flow.shape
            flow_input = flow.view(b, ch * t_flow, fh, fw)

        flow_features = self.flow_encoder(flow_input)
        return rgb_features, flow_features

    def train(self) -> Dict:
        """Run the full training loop."""
        epochs = self.config.get("epochs", 50)

        logger.info(f"Starting stage 2 training for {epochs} epochs")
        logger.info(f"Train: {len(self.train_dataset)}, Val: {len(self.val_dataset)}")

        for epoch in range(epochs):
            t0 = time.time()

            train_metrics = self._train_epoch(epoch)
            val_metrics = self._validate_epoch(epoch)

            elapsed = time.time() - t0

            self.history["train_loss"].append(train_metrics["loss"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["train_f1"].append(train_metrics.get("f1", 0))
            self.history["val_f1"].append(val_metrics.get("f1", 0))

            logger.info(
                f"Epoch {epoch+1}/{epochs} ({elapsed:.1f}s) - "
                f"train_loss: {train_metrics['loss']:.4f}, "
                f"val_loss: {val_metrics['loss']:.4f}, "
                f"val_f1: {val_metrics.get('f1', 0):.4f}"
            )

            should_stop = False
            for cb in self.callbacks:
                result = cb.on_epoch_end(epoch, self.fusion_model, self.optimizer, val_metrics)
                if result and result.get("stop", False):
                    should_stop = True

            if should_stop:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

        return self.history

    def _train_epoch(self, epoch: int) -> Dict:
        self.fusion_model.train()
        self.flow_encoder.train()
        running_loss = 0.0
        total = 0
        tp, fp, fn = 0, 0, 0

        for clips, labels in self.train_loader:
            clips = clips.to(self.device)
            labels = labels.to(self.device)

            rgb_feat, flow_feat = self._extract_features(clips)
            logits = self.fusion_model(rgb_feat, flow_feat).squeeze(-1)
            loss = self.criterion(logits, labels)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(self.fusion_model.parameters()) + list(self.flow_encoder.parameters()),
                self.config.get("max_grad_norm", 1.0)
            )
            self.optimizer.step()

            running_loss += loss.item() * clips.size(0)
            total += labels.size(0)

            preds = (torch.sigmoid(logits) > 0.5).float()
            tp += ((preds == 1) & (labels == 1)).sum().item()
            fp += ((preds == 1) & (labels == 0)).sum().item()
            fn += ((preds == 0) & (labels == 1)).sum().item()

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)

        return {"loss": running_loss / max(total, 1), "f1": f1}

    @torch.no_grad()
    def _validate_epoch(self, epoch: int) -> Dict:
        self.fusion_model.eval()
        self.flow_encoder.eval()
        running_loss = 0.0
        total = 0
        tp, fp, fn = 0, 0, 0

        for clips, labels in self.val_loader:
            clips = clips.to(self.device)
            labels = labels.to(self.device)

            rgb_feat, flow_feat = self._extract_features(clips)
            logits = self.fusion_model(rgb_feat, flow_feat).squeeze(-1)
            loss = self.criterion(logits, labels)

            running_loss += loss.item() * clips.size(0)
            total += labels.size(0)

            preds = (torch.sigmoid(logits) > 0.5).float()
            tp += ((preds == 1) & (labels == 1)).sum().item()
            fp += ((preds == 1) & (labels == 0)).sum().item()
            fn += ((preds == 0) & (labels == 1)).sum().item()

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)

        return {"loss": running_loss / max(total, 1), "f1": f1}
