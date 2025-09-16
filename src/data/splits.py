"""
Game-level train/val/test splitting for NFL impact detection.

Splits are performed at the game level to prevent data leakage between
plays from the same game appearing in both train and test sets.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from collections import defaultdict

from .clip_generator import Clip


class GameLevelSplitter:
    """
    Splits clips into train/val/test sets by game_key.

    This ensures no game appears in more than one split, preventing
    leakage from similar play conditions, camera angles, or teams.

    Args:
        train_ratio: Fraction of games for training.
        val_ratio: Fraction of games for validation.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        seed: int = 42,
    ):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = 1.0 - train_ratio - val_ratio
        self.seed = seed

        if self.test_ratio < 0:
            raise ValueError("train_ratio + val_ratio must be <= 1.0")

    def split(
        self, clips: List[Clip]
    ) -> Tuple[List[Clip], List[Clip], List[Clip]]:
        """
        Split clips into train, val, test by game_key.

        Args:
            clips: Full list of clips to split.

        Returns:
            Tuple of (train_clips, val_clips, test_clips).
        """
        game_to_clips = defaultdict(list)
        for clip in clips:
            game_to_clips[clip.game_key].append(clip)

        game_keys = sorted(game_to_clips.keys())
        rng = np.random.RandomState(self.seed)
        rng.shuffle(game_keys)

        n_games = len(game_keys)
        n_train = int(n_games * self.train_ratio)
        n_val = int(n_games * self.val_ratio)

        train_games = set(game_keys[:n_train])
        val_games = set(game_keys[n_train : n_train + n_val])
        test_games = set(game_keys[n_train + n_val :])

        train_clips = [c for c in clips if c.game_key in train_games]
        val_clips = [c for c in clips if c.game_key in val_games]
        test_clips = [c for c in clips if c.game_key in test_games]

        return train_clips, val_clips, test_clips

    def split_with_stratification(
        self, clips: List[Clip], target_positive_ratio: Optional[float] = None
    ) -> Tuple[List[Clip], List[Clip], List[Clip]]:
        """
        Split with approximate stratification by impact prevalence.

        Games are sorted by their positive clip ratio and distributed
        across splits in a round-robin fashion to balance class distributions.
        """
        game_to_clips = defaultdict(list)
        for clip in clips:
            game_to_clips[clip.game_key].append(clip)

        # Sort games by positive ratio
        game_stats = []
        for gk, gclips in game_to_clips.items():
            pos_ratio = sum(1 for c in gclips if c.has_impact) / len(gclips)
            game_stats.append((gk, pos_ratio, len(gclips)))

        game_stats.sort(key=lambda x: x[1])

        rng = np.random.RandomState(self.seed)

        # Distribute in blocks of 3 to balance positive rates
        train_games, val_games, test_games = set(), set(), set()
        buckets = [train_games, val_games, test_games]
        ratios = [self.train_ratio, self.val_ratio, self.test_ratio]

        for i, (gk, _, _) in enumerate(game_stats):
            # Weighted random assignment based on remaining capacity
            target_counts = [r * len(game_stats) for r in ratios]
            current_counts = [len(b) for b in buckets]
            remaining = [max(0, t - c) for t, c in zip(target_counts, current_counts)]

            total_remaining = sum(remaining)
            if total_remaining == 0:
                buckets[0].add(gk)
                continue

            probs = [r / total_remaining for r in remaining]
            choice = rng.choice(3, p=probs)
            buckets[choice].add(gk)

        train_clips = [c for c in clips if c.game_key in train_games]
        val_clips = [c for c in clips if c.game_key in val_games]
        test_clips = [c for c in clips if c.game_key in test_games]

        return train_clips, val_clips, test_clips

    @staticmethod
    def get_split_stats(
        train: List[Clip], val: List[Clip], test: List[Clip]
    ) -> Dict:
        """Compute summary statistics for each split."""
        def _stats(clips, name):
            n = len(clips)
            pos = sum(1 for c in clips if c.has_impact)
            helmet = sum(1 for c in clips if c.has_helmet_impact)
            games = len(set(c.game_key for c in clips))
            return {
                "split": name,
                "num_clips": n,
                "num_positive": pos,
                "num_helmet_impact": helmet,
                "positive_ratio": pos / max(n, 1),
                "helmet_ratio": helmet / max(n, 1),
                "num_games": games,
            }

        return {
            "train": _stats(train, "train"),
            "val": _stats(val, "val"),
            "test": _stats(test, "test"),
        }
