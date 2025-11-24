"""
Evaluation script for trained impact detection models.

Usage:
    python scripts/evaluate.py --stage 1 --config configs/stage1.yaml --checkpoint checkpoints/stage1/best_model.pt
    python scripts/evaluate.py --stage 2 --config configs/stage2.yaml --checkpoint checkpoints/stage2/best_model.pt
"""

import argparse
import json
import logging
import yaml
from pathlib import Path

import torch
import numpy as np
import pandas as pd

from src.data.clip_generator import ClipGenerator
from src.data.dataset import ImpactClipDataset
from src.data.splits import GameLevelSplitter
from src.models.tsm_resnet import TSMResNet50
from src.models.fusion import SEFusionModule, FlowEncoder
from src.evaluation.metrics import compute_clip_level_metrics
from src.evaluation.threshold_sweep import sweep_thresholds
from src.evaluation.confusion import plot_confusion_matrix, plot_stage2_confusion
from src.visualization.results_plots import plot_pr_curve, plot_threshold_sweep

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate_stage1(config: dict, checkpoint_path: str, output_dir: str):
    """Evaluate stage 1 model on test set."""
    data_cfg = config["data"]
    labels_df = pd.read_csv(data_cfg["labels_csv"])

    generator = ClipGenerator(
        window_size=data_cfg.get("clip_window", 30),
        stride=data_cfg.get("clip_stride", 5),
    )
    clips = generator.generate_clips(data_cfg["video_dir"], labels_df)

    splitter = GameLevelSplitter()
    _, _, test_clips = splitter.split(clips)

    target_size = tuple(data_cfg.get("target_size", [224, 224]))
    test_dataset = ImpactClipDataset(test_clips, target_size=target_size, mode="stage1")
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=8, num_workers=4)

    model = TSMResNet50(n_frames=30, pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for clips_batch, labels_batch in test_loader:
            clips_batch = clips_batch.to(device)
            logits = model(clips_batch).squeeze(-1)
            probs = torch.sigmoid(logits)
            all_preds.extend(probs.cpu().numpy())
            all_labels.extend(labels_batch.numpy())

    preds = np.array(all_preds)
    labels = np.array(all_labels)

    # Threshold sweep
    sweep = sweep_thresholds(preds, labels)
    best_thresh = sweep["best_threshold"]
    logger.info(f"Best threshold: {best_thresh:.3f}, F1: {sweep['best_score']:.4f}")

    # Metrics at best threshold
    metrics = compute_clip_level_metrics(preds, labels, threshold=best_thresh)
    logger.info(f"Test metrics: {metrics}")

    # Save results
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "stage1_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    plot_pr_curve(preds, labels, title="Stage 1 PR Curve", save_path=str(out / "stage1_pr.png"))
    plot_confusion_matrix(preds, labels, threshold=best_thresh, save_path=str(out / "stage1_cm.png"))
    plot_threshold_sweep(sweep, save_path=str(out / "stage1_thresh.png"))

    return metrics


def evaluate_stage2(config: dict, checkpoint_path: str, output_dir: str):
    """Evaluate stage 2 model on test set."""
    data_cfg = config["data"]
    labels_df = pd.read_csv(data_cfg["labels_csv"])

    generator = ClipGenerator(
        window_size=data_cfg.get("clip_window", 30),
        stride=data_cfg.get("clip_stride", 5),
    )
    clips = generator.generate_clips(data_cfg["video_dir"], labels_df)
    clips = [c for c in clips if c.has_impact]

    splitter = GameLevelSplitter()
    _, _, test_clips = splitter.split(clips)

    target_size = tuple(data_cfg.get("target_size", [224, 224]))
    test_dataset = ImpactClipDataset(test_clips, target_size=target_size, mode="stage2")

    logger.info(f"Test set: {len(test_dataset)} impact clips")

    # Placeholder for actual model evaluation with fusion
    logger.info("Stage 2 evaluation requires fusion model weights")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    return {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, required=True, choices=[1, 2])
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.stage == 1:
        evaluate_stage1(config, args.checkpoint, args.output_dir)
    else:
        evaluate_stage2(config, args.checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
