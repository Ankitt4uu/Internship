"""Segmentation-based drivable-area / road detection (SegFormer-B0 fine-tuned on Cityscapes).

Cityscapes class 0 = road. This gives a *road region*, not individual lane lines; it is the
segmentation baseline we compare the classical lane detector against.
"""
from typing import Optional

import cv2
import numpy as np

MODEL_NAME = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
ROAD_ID = 0


class RoadSegmenter:
    """Road / Drivable area semantic segmenter using HuggingFace SegFormer."""
    def __init__(self, device: Optional[str] = None, model_name: str = MODEL_NAME):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = SegformerImageProcessor.from_pretrained(model_name)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_name).to(self.device).eval()

    def road_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Compute binary drivable road mask (uint8 {0, 1}) for an input frame."""
        import torch.nn.functional as F

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        with self.torch.no_grad():
            inputs = self.proc(images=rgb, return_tensors="pt").to(self.device)
            logits = self.model(**inputs).logits
            logits = F.interpolate(
                logits,
                size=frame_bgr.shape[:2],
                mode="bilinear",
                align_corners=False
            )
            mask = (logits.argmax(1)[0].cpu().numpy() == ROAD_ID).astype(np.uint8)
            return mask

    @staticmethod
    def overlay(frame_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.35) -> np.ndarray:
        """Render translucent cyan/blue overlay highlighting the segmented road."""
        tint = frame_bgr.copy()
        tint[mask.astype(bool)] = (255, 120, 0)
        return cv2.addWeighted(tint, alpha, frame_bgr, 1.0 - alpha, 0)

    @staticmethod
    def compute_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        """Compute Intersection over Union between two binary masks."""
        intersection = np.logical_and(mask_a > 0, mask_b > 0).sum()
        union = np.logical_or(mask_a > 0, mask_b > 0).sum()
        return float(intersection / union) if union > 0 else 0.0
