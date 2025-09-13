"""
Video clip dataset with on-the-fly decoding for impact detection training.

Uses PyAV for efficient frame extraction — avoids pre-extracting frames
to disk. Supports both RGB and optical flow inputs.
"""

import av
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Optional, Callable, Tuple
from pathlib import Path

from .clip_generator import Clip


class ImpactClipDataset(Dataset):
    """
    Dataset that loads video clips on-the-fly using PyAV.

    Each sample returns a tensor of shape (C, T, H, W) for the clip
    and an integer label indicating impact presence.

    Args:
        clips: List of Clip objects from ClipGenerator.
        transform: Optional spatial transforms applied per-frame.
        target_size: (H, W) to resize frames to.
        mode: 'stage1' for binary impact detection, 'stage2' for
              helmet-to-helmet classification.
        return_metadata: If True, also return clip metadata dict.
    """

    def __init__(
        self,
        clips: List[Clip],
        transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (224, 224),
        mode: str = "stage1",
        return_metadata: bool = False,
    ):
        self.clips = clips
        self.transform = transform
        self.target_size = target_size
        self.mode = mode
        self.return_metadata = return_metadata

        self._validate_mode()

    def _validate_mode(self):
        if self.mode not in ("stage1", "stage2"):
            raise ValueError(f"Unknown mode: {self.mode}. Use 'stage1' or 'stage2'.")

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int):
        clip = self.clips[idx]
        frames = self._decode_clip(clip)
        frames = self._preprocess(frames)

        if self.mode == "stage1":
            label = int(clip.has_impact)
        else:
            label = int(clip.has_helmet_impact)

        label_tensor = torch.tensor(label, dtype=torch.float32)

        if self.return_metadata:
            meta = {
                "video_path": clip.video_path,
                "start_frame": clip.start_frame,
                "end_frame": clip.end_frame,
                "game_key": clip.game_key,
                "play_id": clip.play_id,
            }
            return frames, label_tensor, meta

        return frames, label_tensor

    def _decode_clip(self, clip: Clip) -> List[np.ndarray]:
        """Decode frames from video using PyAV seek."""
        container = av.open(clip.video_path)
        stream = container.streams.video[0]
        stream.codec_context.skip_frame = "NONKEY"

        frames = []
        frame_idx = 0

        container.seek(clip.start_frame, stream=stream)

        for frame in container.decode(video=0):
            if frame_idx < clip.start_frame:
                frame_idx += 1
                continue
            if frame_idx >= clip.end_frame:
                break

            img = frame.to_ndarray(format="rgb24")
            frames.append(img)
            frame_idx += 1

        container.close()

        # Pad if we got fewer frames than expected
        expected = clip.end_frame - clip.start_frame
        while len(frames) < expected:
            if frames:
                frames.append(frames[-1].copy())
            else:
                h, w = self.target_size
                frames.append(np.zeros((h, w, 3), dtype=np.uint8))

        return frames[:expected]

    def _preprocess(self, frames: List[np.ndarray]) -> torch.Tensor:
        """Resize, normalize, and convert frames to tensor."""
        import cv2

        processed = []
        h, w = self.target_size

        for frame in frames:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)

            if self.transform is not None:
                augmented = self.transform(image=frame)
                frame = augmented["image"]

            # Normalize to [0, 1] then ImageNet stats
            frame = frame.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            frame = (frame - mean) / std

            processed.append(frame)

        # Stack to (T, H, W, C) then permute to (C, T, H, W)
        tensor = np.stack(processed, axis=0)
        tensor = torch.from_numpy(tensor).permute(3, 0, 1, 2).float()

        return tensor

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse frequency weights for the binary label."""
        if self.mode == "stage1":
            positives = sum(1 for c in self.clips if c.has_impact)
        else:
            positives = sum(1 for c in self.clips if c.has_helmet_impact)

        negatives = len(self.clips) - positives
        if positives == 0 or negatives == 0:
            return torch.tensor([1.0])

        weight = negatives / positives
        return torch.tensor([weight], dtype=torch.float32)

    def get_positive_ratio(self) -> float:
        """Return the fraction of positive samples."""
        if self.mode == "stage1":
            positives = sum(1 for c in self.clips if c.has_impact)
        else:
            positives = sum(1 for c in self.clips if c.has_helmet_impact)

        return positives / max(len(self.clips), 1)
