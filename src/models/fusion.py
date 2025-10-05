"""
Squeeze-and-Excitation based multi-stream feature fusion.

Combines RGB appearance features from TSM-ResNet with optical flow
motion features through channel-wise attention. The SE block learns
to weight the relative importance of each stream adaptively.

Reference: Hu et al., "Squeeze-and-Excitation Networks", CVPR 2018.
"""

import torch
import torch.nn as nn
from typing import Optional


class SqueezeExcitation(nn.Module):
    """
    SE block for channel-wise feature recalibration.

    Args:
        channels: Number of input channels.
        reduction: Channel reduction ratio in the bottleneck.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C) feature vector.
        Returns:
            Recalibrated (B, C) feature vector.
        """
        scale = self.excitation(x)
        return x * scale


class SEFusionModule(nn.Module):
    """
    Multi-stream fusion module using SE attention.

    Concatenates features from RGB and flow streams, applies SE
    recalibration, and projects to a shared representation space
    for the final classifier.

    Args:
        rgb_dim: Feature dimension from the RGB stream.
        flow_dim: Feature dimension from the optical flow stream.
        fusion_dim: Output dimension after fusion.
        se_reduction: SE bottleneck reduction ratio.
        dropout: Dropout rate after fusion.
        num_classes: Number of output classes.
    """

    def __init__(
        self,
        rgb_dim: int = 2048,
        flow_dim: int = 512,
        fusion_dim: int = 512,
        se_reduction: int = 16,
        dropout: float = 0.5,
        num_classes: int = 1,
    ):
        super().__init__()
        concat_dim = rgb_dim + flow_dim

        self.rgb_proj = nn.Sequential(
            nn.Linear(rgb_dim, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(inplace=True),
        )

        self.flow_proj = nn.Sequential(
            nn.Linear(flow_dim, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(inplace=True),
        )

        self.se = SqueezeExcitation(fusion_dim * 2, reduction=se_reduction)

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(fusion_dim, num_classes),
        )

    def forward(
        self,
        rgb_features: torch.Tensor,
        flow_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fuse RGB and flow features and classify.

        Args:
            rgb_features: (B, rgb_dim) from TSM-ResNet.
            flow_features: (B, flow_dim) from flow encoder.

        Returns:
            Logits of shape (B, num_classes).
        """
        rgb_proj = self.rgb_proj(rgb_features)
        flow_proj = self.flow_proj(flow_features)

        fused = torch.cat([rgb_proj, flow_proj], dim=1)
        fused = self.se(fused)
        logits = self.classifier(fused)

        return logits

    def get_fusion_features(
        self,
        rgb_features: torch.Tensor,
        flow_features: torch.Tensor,
    ) -> torch.Tensor:
        """Return the fused representation before the classifier head."""
        rgb_proj = self.rgb_proj(rgb_features)
        flow_proj = self.flow_proj(flow_features)
        fused = torch.cat([rgb_proj, flow_proj], dim=1)
        fused = self.se(fused)
        return fused


class FlowEncoder(nn.Module):
    """
    Lightweight CNN encoder for optical flow fields.

    Takes stacked flow magnitude maps and produces a compact feature
    vector for fusion with the RGB stream.

    Args:
        in_channels: Number of input channels (typically 2 * (T-1) for
            stacked dx/dy flow fields).
        feature_dim: Output feature dimension.
    """

    def __init__(self, in_channels: int = 58, feature_dim: int = 512):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d(1),
        )

        self.fc = nn.Linear(256, feature_dim)

    def forward(self, flow: torch.Tensor) -> torch.Tensor:
        """
        Args:
            flow: (B, C_flow, H, W) stacked flow fields.
        Returns:
            (B, feature_dim) feature vector.
        """
        x = self.encoder(flow)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x
