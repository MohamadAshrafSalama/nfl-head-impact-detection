"""
YOLOv8 fine-tuning wrapper for helmet detection in NFL footage.

Wraps the Ultralytics YOLOv8 API for training on helmet bounding boxes
and running inference on individual frames. Detected helmets are then
passed to the tracker for identity association across frames.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


class HelmetDetector:
    """
    YOLOv8-based helmet detector.

    Handles training setup, inference, and result post-processing.
    Expects data in YOLO format with a single 'helmet' class.

    Args:
        model_size: YOLOv8 variant ('n', 's', 'm', 'l', 'x').
        weights_path: Path to pre-trained or fine-tuned weights.
        conf_threshold: Minimum confidence for detections.
        iou_threshold: NMS IoU threshold.
        device: Device string ('cuda', 'cpu', or 'cuda:0').
    """

    def __init__(
        self,
        model_size: str = "m",
        weights_path: Optional[str] = None,
        conf_threshold: float = 0.4,
        iou_threshold: float = 0.45,
        device: str = "cuda",
    ):
        self.model_size = model_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device

        self.model = self._load_model(weights_path)

    def _load_model(self, weights_path: Optional[str]):
        """Load YOLOv8 model from weights or pretrained checkpoint."""
        from ultralytics import YOLO

        if weights_path and os.path.exists(weights_path):
            model = YOLO(weights_path)
        else:
            model = YOLO(f"yolov8{self.model_size}.pt")

        return model

    def train(
        self,
        data_yaml: str,
        epochs: int = 50,
        batch_size: int = 16,
        img_size: int = 1280,
        output_dir: str = "runs/helmet_detect",
        resume: bool = False,
        **kwargs,
    ) -> Dict:
        """
        Fine-tune YOLOv8 on helmet detection data.

        Args:
            data_yaml: Path to YOLO-format data.yaml.
            epochs: Number of training epochs.
            batch_size: Batch size.
            img_size: Input image size.
            output_dir: Directory for training outputs.
            resume: Whether to resume from last checkpoint.

        Returns:
            Dict with training metrics.
        """
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=img_size,
            project=output_dir,
            device=self.device,
            resume=resume,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            patience=10,
            save=True,
            **kwargs,
        )
        return results

    def detect(
        self,
        frame: np.ndarray,
        return_crops: bool = False,
    ) -> List[Dict]:
        """
        Run helmet detection on a single frame.

        Args:
            frame: BGR image as numpy array (H, W, 3).
            return_crops: If True, include cropped helmet images.

        Returns:
            List of detection dicts with keys:
                bbox: [x1, y1, x2, y2]
                confidence: float
                crop: Optional[np.ndarray]
        """
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy().tolist()
                conf = float(boxes.conf[i].cpu())

                det = {
                    "bbox": bbox,
                    "confidence": conf,
                }

                if return_crops:
                    x1, y1, x2, y2 = [int(v) for v in bbox]
                    crop = frame[y1:y2, x1:x2]
                    det["crop"] = crop

                detections.append(det)

        return detections

    def detect_batch(
        self,
        frames: List[np.ndarray],
    ) -> List[List[Dict]]:
        """Run detection on a batch of frames."""
        all_detections = []
        results = self.model.predict(
            frames,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )

        for result in results:
            frame_dets = []
            boxes = result.boxes
            if boxes is not None:
                for i in range(len(boxes)):
                    bbox = boxes.xyxy[i].cpu().numpy().tolist()
                    conf = float(boxes.conf[i].cpu())
                    frame_dets.append({"bbox": bbox, "confidence": conf})
            all_detections.append(frame_dets)

        return all_detections

    def export(self, format: str = "onnx", output_path: Optional[str] = None):
        """Export the model to the specified format."""
        self.model.export(format=format)
