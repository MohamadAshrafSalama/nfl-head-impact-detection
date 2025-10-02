"""
RAFT optical flow extraction for motion features.

Computes dense optical flow between consecutive frames using the RAFT
architecture. Flow fields are used as an auxiliary input stream for
the impact fusion model.

Reference: Teed & Deng, "RAFT: Recurrent All-Pairs Field Transforms
for Optical Flow", ECCV 2020.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Tuple


class RAFTFlowExtractor:
    """
    Wrapper for RAFT optical flow computation.

    Extracts flow fields between consecutive frames and optionally
    computes magnitude/angle representations for downstream fusion.

    Args:
        model_name: RAFT variant to load from torchvision.
        device: Compute device.
        iters: Number of RAFT refinement iterations at inference.
    """

    def __init__(
        self,
        model_name: str = "raft_small",
        device: str = "cuda",
        iters: int = 12,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.iters = iters
        self.model = self._load_model(model_name)

    def _load_model(self, model_name: str) -> nn.Module:
        """Load pretrained RAFT model from torchvision."""
        from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

        if model_name == "raft_small":
            weights = Raft_Small_Weights.DEFAULT
            model = raft_small(weights=weights)
        else:
            # Fall back to raft_small for other variants
            weights = Raft_Small_Weights.DEFAULT
            model = raft_small(weights=weights)

        model = model.to(self.device)
        model.eval()
        return model

    @torch.no_grad()
    def extract_flow(
        self,
        frame1: torch.Tensor,
        frame2: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute optical flow between two frames.

        Args:
            frame1: First frame tensor (B, 3, H, W), values in [0, 255].
            frame2: Second frame tensor (B, 3, H, W), values in [0, 255].

        Returns:
            Flow tensor of shape (B, 2, H, W) with (dx, dy) channels.
        """
        frame1 = frame1.to(self.device)
        frame2 = frame2.to(self.device)

        # RAFT expects inputs in [0, 255]
        if frame1.max() <= 1.0:
            frame1 = frame1 * 255.0
            frame2 = frame2 * 255.0

        # Pad to multiple of 8
        _, _, h, w = frame1.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h > 0 or pad_w > 0:
            frame1 = F.pad(frame1, [0, pad_w, 0, pad_h], mode="replicate")
            frame2 = F.pad(frame2, [0, pad_w, 0, pad_h], mode="replicate")

        flow_predictions = self.model(frame1, frame2, num_flow_updates=self.iters)
        flow = flow_predictions[-1]

        # Remove padding
        if pad_h > 0 or pad_w > 0:
            flow = flow[:, :, :h, :w]

        return flow

    @torch.no_grad()
    def extract_clip_flow(
        self,
        frames: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract flow for all consecutive frame pairs in a clip.

        Args:
            frames: Clip tensor of shape (B, C, T, H, W).

        Returns:
            Flow tensor of shape (B, 2, T-1, H, W).
        """
        b, c, t, h, w = frames.shape
        flows = []

        for i in range(t - 1):
            f1 = frames[:, :, i, :, :]
            f2 = frames[:, :, i + 1, :, :]
            flow = self.extract_flow(f1, f2)
            flows.append(flow)

        # Stack along temporal dimension
        flow_tensor = torch.stack(flows, dim=2)
        return flow_tensor

    @staticmethod
    def flow_to_magnitude_angle(flow: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert flow field to magnitude and angle representation.

        Args:
            flow: Flow tensor (B, 2, H, W) or (B, 2, T, H, W).

        Returns:
            magnitude: Flow magnitude.
            angle: Flow angle in radians.
        """
        dx = flow[:, 0:1]
        dy = flow[:, 1:2]

        magnitude = torch.sqrt(dx ** 2 + dy ** 2 + 1e-8)
        angle = torch.atan2(dy, dx)

        return magnitude, angle

    @staticmethod
    def flow_to_rgb(flow: np.ndarray) -> np.ndarray:
        """
        Convert a single flow field to RGB visualization using HSV encoding.

        Args:
            flow: Flow array of shape (2, H, W) or (H, W, 2).

        Returns:
            RGB image of shape (H, W, 3), values in [0, 255].
        """
        import cv2

        if flow.shape[0] == 2:
            flow = flow.transpose(1, 2, 0)

        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
        hsv[..., 0] = angle * 180 / np.pi / 2
        hsv[..., 1] = 255
        hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return rgb
