"""
Temporal Shift Module (TSM) with ResNet-50 backbone for clip-level
impact classification.

The TSM approach shifts a portion of channels along the temporal dimension
before each residual block, enabling temporal reasoning without additional
parameters or compute overhead.

Reference: Lin et al., "TSM: Temporal Shift Module for Efficient Video
Understanding", ICCV 2019.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional


class TemporalShift(nn.Module):
    """
    Temporal shift operation that moves a fraction of channels forward
    and backward in time.

    Args:
        n_frames: Number of frames in each clip.
        shift_fraction: Fraction of channels to shift (split equally
            between forward and backward).
    """

    def __init__(self, n_frames: int = 30, shift_fraction: float = 0.125):
        super().__init__()
        self.n_frames = n_frames
        self.shift_fraction = shift_fraction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply temporal shift.

        Args:
            x: Input tensor of shape (B*T, C, H, W).

        Returns:
            Shifted tensor of same shape.
        """
        bt, c, h, w = x.shape
        t = self.n_frames
        b = bt // t

        x = x.view(b, t, c, h, w)

        shift_amount = int(c * self.shift_fraction)
        out = x.clone()

        # Shift forward: move future frames into current
        out[:, 1:, :shift_amount, :, :] = x[:, :-1, :shift_amount, :, :]
        out[:, 0, :shift_amount, :, :] = 0

        # Shift backward: move past frames into current
        out[:, :-1, shift_amount:2*shift_amount, :, :] = x[:, 1:, shift_amount:2*shift_amount, :, :]
        out[:, -1, shift_amount:2*shift_amount, :, :] = 0

        return out.view(bt, c, h, w)


class TSMResNet50(nn.Module):
    """
    ResNet-50 with Temporal Shift Modules inserted before each
    residual block.

    Takes input of shape (B, C, T, H, W) and produces a single
    logit for binary classification.

    Args:
        n_frames: Number of frames per clip.
        pretrained: Whether to use ImageNet pretrained weights.
        shift_fraction: Channel fraction to shift temporally.
        dropout: Dropout rate before the final classifier.
        num_classes: Number of output classes (1 for binary).
    """

    def __init__(
        self,
        n_frames: int = 30,
        pretrained: bool = True,
        shift_fraction: float = 0.125,
        dropout: float = 0.5,
        num_classes: int = 1,  # binary output
    ):
        super().__init__()
        self.n_frames = n_frames

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)

        # Insert TSM before each layer group
        self.tsm_layers = nn.ModuleList()
        layer_groups = [backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4]
        for layer_group in layer_groups:
            tsm = TemporalShift(n_frames=n_frames, shift_fraction=shift_fraction)
            self.tsm_layers.append(tsm)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool

        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, C, T, H, W).

        Returns:
            Logits of shape (B, num_classes).
        """
        b, c, t, h, w = x.shape

        # Reshape to (B*T, C, H, W) for 2D convolutions
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(b * t, c, h, w)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        layers = [self.layer1, self.layer2, self.layer3, self.layer4]
        for tsm, layer in zip(self.tsm_layers, layers):
            x = tsm(x)
            x = layer(x)

        x = self.avgpool(x)
        x = x.view(b, t, -1)

        # Temporal average pooling
        x = x.mean(dim=1)

        x = self.dropout(x)
        x = self.fc(x)

        return x

    def get_feature_dim(self) -> int:
        """Return the dimension of the feature vector before the classifier."""
        return 2048


def build_tsm_resnet(
    n_frames: int = 30,
    pretrained: bool = True,
    num_classes: int = 1,  # binary output
    **kwargs,
) -> TSMResNet50:
    """Factory function for creating TSM-ResNet50 models."""
    return TSMResNet50(
        n_frames=n_frames,
        pretrained=pretrained,
        num_classes=num_classes,
        **kwargs,
    )
