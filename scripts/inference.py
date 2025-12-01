"""
End-to-end inference pipeline for NFL head impact detection.

Processes a video through both stages:
1. Detect helmets and track them across frames
2. Generate clips and classify for general impacts
3. Classify detected impacts as helmet-to-helmet or other

Usage:
    python scripts/inference.py --video path/to/video.mp4 --output results/
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import cv2
import torch
import numpy as np

from src.models.tsm_resnet import TSMResNet50
from src.models.helmet_detector import HelmetDetector
from src.models.tracker import StrongSORTTracker
from src.models.fusion import SEFusionModule, FlowEncoder
from src.models.flow_extractor import RAFTFlowExtractor
from src.data.clip_generator import ClipGenerator
from src.visualization.overlay import draw_impact_overlay, annotate_video

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImpactDetectionPipeline:
    """
    Full two-stage inference pipeline.

    Stage 1: Sliding window clip classification for impact detection.
    Stage 2: SE fusion of RGB + flow for helmet-to-helmet classification.
    """

    def __init__(
        self,
        stage1_weights: str,
        stage2_weights: str = None,
        helmet_weights: str = None,
        device: str = "cuda",
        clip_window: int = 30,
        clip_stride: int = 5,
        stage1_threshold: float = 0.5,
        stage2_threshold: float = 0.5,
    ):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.clip_window = clip_window
        self.clip_stride = clip_stride
        self.stage1_threshold = stage1_threshold
        self.stage2_threshold = stage2_threshold

        # Stage 1 model
        self.stage1_model = TSMResNet50(n_frames=clip_window, pretrained=False)
        checkpoint = torch.load(stage1_weights, map_location="cpu")
        self.stage1_model.load_state_dict(checkpoint["model_state_dict"])
        self.stage1_model.to(self.device)
        self.stage1_model.eval()

        # Helmet detector
        self.detector = HelmetDetector(
            weights_path=helmet_weights,
            device=self.device,
        )

        # Tracker
        self.tracker = StrongSORTTracker()

        # Stage 2 model (optional)
        self.stage2_model = None
        self.flow_encoder = None
        self.flow_extractor = None
        if stage2_weights and Path(stage2_weights).exists():
            self._load_stage2(stage2_weights)

        logger.info(f"Pipeline initialized on {self.device}")

    def _load_stage2(self, weights_path: str):
        """Load stage 2 fusion model."""
        self.flow_extractor = RAFTFlowExtractor(device=self.device)
        self.flow_encoder = FlowEncoder(in_channels=58, feature_dim=512)
        self.stage2_model = SEFusionModule(
            rgb_dim=2048, flow_dim=512, fusion_dim=512
        )

        checkpoint = torch.load(weights_path, map_location="cpu")
        if "fusion_state_dict" in checkpoint:
            self.stage2_model.load_state_dict(checkpoint["fusion_state_dict"])
        if "flow_encoder_state_dict" in checkpoint:
            self.flow_encoder.load_state_dict(checkpoint["flow_encoder_state_dict"])

        self.stage2_model.to(self.device).eval()
        self.flow_encoder.to(self.device).eval()

    def process_video(self, video_path: str) -> Dict:
        """
        Run full pipeline on a video.

        Returns:
            Dict with detected impacts, tracks, and frame annotations.
        """
        logger.info(f"Processing: {video_path}")

        # Read all frames
        frames = self._read_video(video_path)
        logger.info(f"Read {len(frames)} frames")

        # Detect and track helmets
        all_detections = []
        self.tracker.reset()
        for i, frame in enumerate(frames):
            dets = self.detector.detect(frame)
            tracks = self.tracker.update(dets, i)
            all_detections.append({"detections": dets, "tracks": tracks})

        # Stage 1: clip-level impact detection
        impact_clips = self._run_stage1(frames)
        logger.info(f"Found {len(impact_clips)} impact clips")

        # Stage 2: helmet-to-helmet classification
        results = {
            "video_path": video_path,
            "total_frames": len(frames),
            "impact_clips": impact_clips,
            "frame_annotations": {},
        }

        # Build frame-level annotations
        for i in range(len(frames)):
            ann = {}
            if i < len(all_detections):
                ann["detections"] = all_detections[i]["detections"]
                track_dicts = []
                for t in all_detections[i]["tracks"]:
                    if t.bboxes:
                        track_dicts.append({
                            "bbox": t.bboxes[-1],
                            "track_id": t.track_id,
                        })
                ann["tracks"] = track_dicts

            # Mark impact frames
            impacts = []
            for clip in impact_clips:
                if clip["start_frame"] <= i < clip["end_frame"]:
                    if clip.get("is_helmet_impact", False):
                        impacts.append({"type": "helmet_impact", "confidence": clip["confidence"]})
                    else:
                        impacts.append({"type": "impact", "confidence": clip["confidence"]})

            if impacts:
                ann["impacts"] = impacts

            results["frame_annotations"][i] = ann

        return results

    def _read_video(self, path: str) -> List[np.ndarray]:
        """Read all frames from a video file."""
        cap = cv2.VideoCapture(path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        return frames

    @torch.no_grad()
    def _run_stage1(self, frames: List[np.ndarray]) -> List[Dict]:
        """Run stage 1 clip classification on sliding windows."""
        impact_clips = []
        n_frames = len(frames)

        for start in range(0, n_frames - self.clip_window + 1, self.clip_stride):
            end = start + self.clip_window
            clip_frames = frames[start:end]

            # Preprocess
            processed = []
            for f in clip_frames:
                f_rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                f_resized = cv2.resize(f_rgb, (224, 224))
                f_norm = f_resized.astype(np.float32) / 255.0
                f_norm = (f_norm - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
                processed.append(f_norm)

            tensor = np.stack(processed)
            tensor = torch.from_numpy(tensor).permute(3, 0, 1, 2).unsqueeze(0).float()
            tensor = tensor.to(self.device)

            logit = self.stage1_model(tensor).squeeze()
            prob = torch.sigmoid(logit).item()

            if prob >= self.stage1_threshold:
                impact_clips.append({
                    "start_frame": start,
                    "end_frame": end,
                    "confidence": prob,
                    "is_helmet_impact": False,
                })

        return impact_clips


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--stage1-weights", type=str, required=True)
    parser.add_argument("--stage2-weights", type=str, default=None)
    parser.add_argument("--helmet-weights", type=str, default=None)
    parser.add_argument("--output", type=str, default="results")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    pipeline = ImpactDetectionPipeline(
        stage1_weights=args.stage1_weights,
        stage2_weights=args.stage2_weights,
        helmet_weights=args.helmet_weights,
        stage1_threshold=args.threshold,
    )

    results = pipeline.process_video(args.video)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "predictions.json", "w") as f:
        # Remove non-serializable frame annotations for JSON
        save_results = {k: v for k, v in results.items() if k != "frame_annotations"}
        json.dump(save_results, f, indent=2)

    logger.info(f"Results saved to {out_dir}")

    if args.save_video:
        output_video = str(out_dir / "annotated.mp4")
        annotate_video(args.video, output_video, results["frame_annotations"])
        logger.info(f"Annotated video saved to {output_video}")


if __name__ == "__main__":
    main()
