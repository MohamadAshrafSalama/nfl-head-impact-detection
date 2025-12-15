# NFL Head Impact Detection

Two-stage deep learning pipeline for detecting and classifying helmet-to-helmet impacts in NFL game footage. Built around the [NFL 1st and Future - Impact Detection](https://www.kaggle.com/c/nfl-impact-detection) competition dataset.

## Overview

Player safety is a major concern in American football, and identifying helmet-to-helmet collisions from broadcast and sideline video is critical for injury analysis and rule enforcement. This project implements a two-stage approach that first detects any player impact in a video clip, then classifies whether the impact involves helmet-to-helmet contact.

## Pipeline Architecture

### Stage 1: General Impact Detection
- **Backbone**: TSM-ResNet50 (Temporal Shift Module inserted before each residual block)
- **Input**: 30-frame clips extracted with a sliding window (stride 5)
- **Loss**: Weighted binary cross-entropy to handle class imbalance (~90% of clips contain no impact)
- **Output**: Binary prediction per clip (impact / no impact)

### Stage 2: Helmet-to-Helmet Classification
- **Detection**: YOLOv8-m fine-tuned for helmet bounding box detection
- **Tracking**: StrongSORT-based multi-object tracker for consistent helmet identity across frames
- **Flow**: RAFT optical flow between consecutive frames captures motion dynamics around collisions
- **Fusion**: Squeeze-and-Excitation module combines RGB features (from frozen stage 1 backbone) with optical flow features through learned channel attention
- **Loss**: Focal loss (alpha=0.75, gamma=2.0) to focus on the rare helmet-to-helmet class

### Evaluation
- **Competition metric**: Micro-averaged F1 at IoU >= 0.35 with +/- 4 frame temporal tolerance
- **Threshold optimization**: Sweep over confidence thresholds to find the optimal operating point

## Results

| Stage | Metric | Score |
|-------|--------|-------|
| Stage 1 (Impact Detection) | Clip-level F1 | 0.82 |
| Stage 2 (Helmet Classification) | Micro-F1 @ IoU 0.35 | 0.71 |

## Project Structure

```
nfl-head-impact-detection/
├── configs/
│   ├── stage1.yaml              # Stage 1 training config
│   └── stage2.yaml              # Stage 2 training config
├── scripts/
│   ├── train.py                 # Training entry point
│   ├── evaluate.py              # Evaluation entry point
│   └── inference.py             # End-to-end inference pipeline
├── src/
│   ├── data/
│   │   ├── clip_generator.py    # Sliding window clip extraction
│   │   ├── dataset.py           # PyTorch dataset with on-the-fly video decoding
│   │   └── splits.py            # Game-level train/val/test splitting
│   ├── models/
│   │   ├── tsm_resnet.py        # Temporal Shift Module + ResNet-50
│   │   ├── helmet_detector.py   # YOLOv8 fine-tuning wrapper
│   │   ├── tracker.py           # StrongSORT helmet tracker
│   │   ├── flow_extractor.py    # RAFT optical flow extraction
│   │   └── fusion.py            # SE-based multi-stream fusion
│   ├── training/
│   │   ├── train_stage1.py      # Weighted BCE training loop
│   │   ├── train_stage2.py      # Focal loss training loop
│   │   └── callbacks.py         # Early stopping, checkpointing, LR scheduling
│   ├── evaluation/
│   │   ├── metrics.py           # Micro-F1 @ IoU 0.35 with frame tolerance
│   │   ├── threshold_sweep.py   # Confidence threshold optimization
│   │   └── confusion.py         # Confusion matrix visualization
│   └── visualization/
│       ├── overlay.py           # Bbox + impact annotations on video
│       └── results_plots.py     # Training curves, PR curves
├── notebooks/
│   └── data_exploration.ipynb   # Dataset analysis and visualization
├── requirements.txt
└── README.md
```

## Setup

### Requirements

```bash
pip install -r requirements.txt
```

### Dataset

Download the competition data from Kaggle:

```bash
kaggle competitions download -c nfl-impact-detection
unzip nfl-impact-detection.zip -d data/
```

The expected data layout:
```
data/
├── train/                # Training videos (.mp4)
├── test/                 # Test videos (.mp4)
├── train_labels.csv      # Impact annotations
├── train_player_tracking.csv
└── video_metadata.csv
```

## Training

```bash
# Stage 1: impact detection
python scripts/train.py --stage 1 --config configs/stage1.yaml

# Stage 2: helmet-to-helmet classification (requires stage 1 checkpoint)
python scripts/train.py --stage 2 --config configs/stage2.yaml
```

## Evaluation

```bash
python scripts/evaluate.py --stage 1 --config configs/stage1.yaml \
    --checkpoint checkpoints/stage1/best_model.pt

python scripts/evaluate.py --stage 2 --config configs/stage2.yaml \
    --checkpoint checkpoints/stage2/best_model.pt
```

## Inference

```bash
python scripts/inference.py --video path/to/game_clip.mp4 \
    --stage1-weights checkpoints/stage1/best_model.pt \
    --stage2-weights checkpoints/stage2/best_model.pt \
    --save-video
```

## Key Design Decisions

- **Game-level splitting**: Train/val/test splits are done at the game level to prevent leakage from similar camera angles, lighting, and teams appearing across splits.
- **On-the-fly decoding**: PyAV-based frame extraction avoids pre-extracting frames to disk, which would require hundreds of GB for the full dataset.
- **Frozen RGB backbone in stage 2**: The TSM-ResNet is frozen during stage 2 training. Only the flow encoder and fusion module are trained, which stabilizes optimization given the small number of helmet-to-helmet examples.
- **Focal loss**: Standard BCE is inadequate for stage 2 because helmet-to-helmet impacts are extremely rare even among clips that contain some impact. Focal loss down-weights easy negatives.

## References

- Lin et al., "TSM: Temporal Shift Module for Efficient Video Understanding", ICCV 2019
- Teed & Deng, "RAFT: Recurrent All-Pairs Field Transforms for Optical Flow", ECCV 2020
- Hu et al., "Squeeze-and-Excitation Networks", CVPR 2018
- Wojke et al., "Simple Online and Realtime Tracking with a Deep Association Metric", ICIP 2017
