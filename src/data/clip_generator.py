"""
Sliding window clip generator for NFL impact detection videos.

Produces fixed-length clips from game footage with configurable window size
and stride. Each clip is tagged with its source video, start frame, and
any impact labels that fall within the window.
"""

import os
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

import pandas as pd
import numpy as np


@dataclass
class Clip:
    """A single clip extracted from a game video."""
    video_path: str
    game_key: int
    play_id: int
    view: str
    start_frame: int
    end_frame: int
    labels: List[Dict] = field(default_factory=list)
    has_impact: bool = False
    has_helmet_impact: bool = False


class ClipGenerator:
    """
    Generates fixed-length sliding window clips from NFL game videos.

    Each video is split into overlapping clips of `window_size` frames
    with a step of `stride` frames. Labels from the annotations CSV are
    mapped onto each clip based on frame overlap.

    Args:
        window_size: Number of frames per clip.
        stride: Step size between consecutive clip start frames.
        min_visible_frames: Minimum frames an impact must overlap with
            the clip window to be included as a label.
    """

    def __init__(
        self,
        window_size: int = 30,
        stride: int = 5,
        min_visible_frames: int = 3,
    ):
        self.window_size = window_size
        self.stride = stride
        self.min_visible_frames = min_visible_frames

    def generate_clips(
        self,
        video_dir: str,
        labels_df: pd.DataFrame,
        video_metadata: Optional[pd.DataFrame] = None,
    ) -> List[Clip]:
        """
        Generate clips for all videos in a directory.

        Args:
            video_dir: Path to directory containing .mp4 files.
            labels_df: DataFrame with columns [video, frame, label, ...].
            video_metadata: Optional DataFrame with total frame counts per video.

        Returns:
            List of Clip objects with associated labels.
        """
        video_dir = Path(video_dir)
        all_clips = []

        video_files = sorted(video_dir.glob("*.mp4"))
        for vpath in video_files:
            video_name = vpath.stem
            video_labels = labels_df[labels_df["video"] == video_name]

            total_frames = self._get_frame_count(vpath, video_metadata)
            if total_frames is None:
                continue

            clips = self._generate_for_video(
                str(vpath), video_name, video_labels, total_frames
            )
            all_clips.extend(clips)

        return all_clips

    def _generate_for_video(
        self,
        video_path: str,
        video_name: str,
        labels_df: pd.DataFrame,
        total_frames: int,
    ) -> List[Clip]:
        """Generate sliding window clips for a single video."""
        clips = []
        parts = self._parse_video_name(video_name)

        for start in range(0, total_frames - self.window_size + 1, self.stride):
            end = start + self.window_size

            clip_labels = self._get_clip_labels(labels_df, start, end)
            has_impact = len(clip_labels) > 0
            has_helmet = any(
                lbl.get("impact_type") == "helmet_to_helmet"
                for lbl in clip_labels
            )

            clip = Clip(
                video_path=video_path,
                game_key=parts.get("game_key", 0),
                play_id=parts.get("play_id", 0),
                view=parts.get("view", "unknown"),
                start_frame=start,
                end_frame=end,
                labels=clip_labels,
                has_impact=has_impact,
                has_helmet_impact=has_helmet,
            )
            clips.append(clip)

        return clips

    def _get_clip_labels(
        self, labels_df: pd.DataFrame, start: int, end: int
    ) -> List[Dict]:
        """Extract labels that overlap sufficiently with the clip window."""
        if labels_df.empty:
            return []

        mask = (labels_df["frame"] >= start) & (labels_df["frame"] < end)
        overlapping = labels_df[mask]

        if len(overlapping) < self.min_visible_frames:
            return []

        return overlapping.to_dict("records")

    def _get_frame_count(
        self, video_path: Path, metadata: Optional[pd.DataFrame]
    ) -> Optional[int]:
        """Get total frame count from metadata or by probing the video."""
        if metadata is not None:
            name = video_path.stem
            row = metadata[metadata["video"] == name]
            if not row.empty:
                return int(row.iloc[0]["total_frames"])

        try:
            import av
            container = av.open(str(video_path))
            stream = container.streams.video[0]
            count = stream.frames
            container.close()
            return count if count > 0 else None
        except Exception:
            return None

    @staticmethod
    def _parse_video_name(name: str) -> Dict:
        """Parse game_key, play_id, and view from standard NFL filename format."""
        parts = name.split("_")
        result = {}
        if len(parts) >= 3:
            try:
                result["game_key"] = int(parts[0])
                result["play_id"] = int(parts[1])
                result["view"] = parts[2]
            except ValueError:
                pass
        return result

    def save_clips_manifest(self, clips: List[Clip], output_path: str):
        """Save clip metadata to a JSON manifest file."""
        records = []
        for clip in clips:
            records.append({
                "video_path": clip.video_path,
                "game_key": clip.game_key,
                "play_id": clip.play_id,
                "view": clip.view,
                "start_frame": clip.start_frame,
                "end_frame": clip.end_frame,
                "has_impact": clip.has_impact,
                "has_helmet_impact": clip.has_helmet_impact,
                "num_labels": len(clip.labels),
            })

        with open(output_path, "w") as f:
            json.dump(records, f, indent=2)

    def load_clips_manifest(self, manifest_path: str) -> List[Dict]:
        """Load a previously saved clips manifest."""
        with open(manifest_path) as f:
            return json.load(f)
