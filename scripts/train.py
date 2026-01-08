"""
Main training script for both stages of the impact detection pipeline.

Usage:
    python scripts/train.py --stage 1 --config configs/stage1.yaml
    python scripts/train.py --stage 2 --config configs/stage2.yaml
"""

import argparse
import logging
import yaml
from pathlib import Path

import torch
import pandas as pd

from src.data.clip_generator import ClipGenerator
from src.data.dataset import ImpactClipDataset
from src.data.splits import GameLevelSplitter
from src.models.tsm_resnet import TSMResNet50
from src.models.fusion import SEFusionModule, FlowEncoder
from src.training.train_stage1 import Stage1Trainer
from src.training.train_stage2 import Stage2Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def prepare_data(config: dict, mode: str = "stage1"):
    """Generate clips and split into train/val datasets."""
    data_cfg = config["data"]

    labels_df = pd.read_csv(data_cfg["labels_csv"])
    metadata_df = None
    if "metadata_csv" in data_cfg:
        metadata_csv = data_cfg["metadata_csv"]
        if Path(metadata_csv).exists():
            metadata_df = pd.read_csv(metadata_csv)

    generator = ClipGenerator(
        window_size=data_cfg.get("clip_window", 30),
        stride=data_cfg.get("clip_stride", 5),
        min_visible_frames=data_cfg.get("min_visible_frames", 3),
    )

    logger.info(f"Scanning videos in {data_cfg["video_dir"]}")
    clips = generator.generate_clips(data_cfg["video_dir"], labels_df, metadata_df)
    logger.info(f"Generated {len(clips)} clips")

    # Filter to impacts only for stage 2
    if mode == "stage2" and data_cfg.get("filter_impacts_only", False):
        clips = [c for c in clips if c.has_impact]
        logger.info(f"Filtered to {len(clips)} impact clips for stage 2")

    splitter = GameLevelSplitter(
        train_ratio=data_cfg.get("train_ratio", 0.7),
        val_ratio=data_cfg.get("val_ratio", 0.15),
    )
    train_clips, val_clips, test_clips = splitter.split(clips)

    stats = splitter.get_split_stats(train_clips, val_clips, test_clips)
    for split_name, split_stats in stats.items():
        logger.info(f"{split_name}: {split_stats}")

    target_size = tuple(data_cfg.get("target_size", [224, 224]))

    train_dataset = ImpactClipDataset(train_clips, target_size=target_size, mode=mode)
    val_dataset = ImpactClipDataset(val_clips, target_size=target_size, mode=mode)

    return train_dataset, val_dataset


def train_stage1(config: dict):
    """Train stage 1 impact detection model."""
    train_dataset, val_dataset = prepare_data(config, mode="stage1")

    model_cfg = config["model"]
    model = TSMResNet50(
        n_frames=model_cfg.get("n_frames", 30),
        pretrained=model_cfg.get("pretrained", True),
        shift_fraction=model_cfg.get("shift_fraction", 0.125),
        dropout=model_cfg.get("dropout", 0.5),
        num_classes=model_cfg.get("num_classes", 1),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    trainer = Stage1Trainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=config["training"],
        device=device,
        output_dir=config["output"]["checkpoint_dir"],
    )

    history = trainer.train()
    logger.info("Stage 1 training complete")
    return history


def train_stage2(config: dict):
    """Train stage 2 helmet impact classification model."""
    train_dataset, val_dataset = prepare_data(config, mode="stage2")

    model_cfg = config["model"]

    # Load frozen RGB backbone from stage 1
    rgb_model = TSMResNet50(n_frames=30, pretrained=False)
    rgb_weights = model_cfg.get("rgb_weights")
    if rgb_weights and Path(rgb_weights).exists():
        checkpoint = torch.load(rgb_weights, map_location="cpu")
        rgb_model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"Loaded stage 1 weights from {rgb_weights}")

    fusion_model = SEFusionModule(
        rgb_dim=2048,
        flow_dim=model_cfg.get("flow_feature_dim", 512),
        fusion_dim=model_cfg.get("fusion_dim", 512),
        se_reduction=model_cfg.get("se_reduction", 16),
        dropout=model_cfg.get("dropout", 0.5),
    )

    flow_encoder = FlowEncoder(
        in_channels=model_cfg.get("flow_encoder_channels", 58),
        feature_dim=model_cfg.get("flow_feature_dim", 512),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    trainer = Stage2Trainer(
        rgb_model=rgb_model,
        fusion_model=fusion_model,
        flow_encoder=flow_encoder,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=config["training"],
        device=device,
        output_dir=config["output"]["checkpoint_dir"],
    )

    history = trainer.train()
    logger.info("Stage 2 training complete")
    return history


def main():
    parser = argparse.ArgumentParser(description="Train NFL impact detection models")
    parser.add_argument("--stage", type=int, required=True, choices=[1, 2])
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = load_config(args.config)

    if args.stage == 1:
        train_stage1(config)
    else:
        train_stage2(config)


if __name__ == "__main__":
    main()
