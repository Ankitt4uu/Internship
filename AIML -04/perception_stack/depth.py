"""Monocular depth with MiDaS + metric calibration against a pinhole-camera estimate.

MiDaS outputs *relative inverse depth* (larger = closer, arbitrary scale). To report metres we
estimate a scale k online: distance ~= k / inv_depth, where k is the running median of
(pinhole_distance * inv_depth) over detections of classes with a known real-world height.

Pinhole formula: distance = focal_px * real_height_m / bbox_height_px.
"""
import math
from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np

# Prior bounding box heights (in meters) for standard road objects
KNOWN_HEIGHT_M = {
    "car": 1.5,
    "van": 1.9,
    "truck": 3.0,
    "bus": 3.0,
    "tram": 3.2,
    "pedestrian": 1.7,
    "person": 1.7,
    "cyclist": 1.7,
    "bicycle": 1.7,
    "motorcycle": 1.5,
    "motorbike": 1.5,
    "rider": 1.7,
}


def focal_from_hfov(width_px: int, hfov_deg: float) -> float:
    """Calculate focal length in pixels from camera horizontal FOV and image width."""
    return width_px / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))


def pinhole_distance(bbox_h_px: float, cls_name: str, focal_px: float) -> Optional[float]:
    """Estimate distance (m) to an object using geometric pinhole camera model."""
    h = KNOWN_HEIGHT_M.get(cls_name.lower())
    if h is None or bbox_h_px < 8.0:
        return None
    return float(focal_px * h / bbox_h_px)


class MidasDepth:
    """MiDaS monocular relative depth estimation with online metric scale calibration."""
    def __init__(self, model_type: str = "MiDaS_small", device: Optional[str] = None):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_type = model_type
        self.torch = torch

        # Load PyTorch Hub MiDaS model
        self.model = torch.hub.load("intel-isl/MiDaS", model_type).to(self.device).eval()
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        if model_type in ("DPT_Large", "DPT_Hybrid"):
            self.transform = transforms.dpt_transform
        else:
            self.transform = transforms.small_transform

        self._k = deque(maxlen=300)

    def predict(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Returns relative inverse depth, matching frame dimensions (H, W)."""
        import torch.nn.functional as F

        rgb = frame_bgr[:, :, ::-1]
        with self.torch.no_grad():
            inp = self.transform(rgb).to(self.device)
            pred = self.model(inp)
            pred = F.interpolate(
                pred.unsqueeze(1),
                size=frame_bgr.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze()
            return pred.cpu().numpy()

    @staticmethod
    def box_inv_depth(depth: np.ndarray, xyxy) -> float:
        """Extract robust median inverse depth from the central 50% patch of a bounding box."""
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        h, w = depth.shape
        # Center 50% avoids boundary pixels and background bleed
        cx1, cx2 = x1 + (x2 - x1) // 4, x2 - (x2 - x1) // 4
        cy1, cy2 = y1 + (y2 - y1) // 4, y2 - (y2 - y1) // 4
        patch = depth[max(cy1, 0):min(cy2, h), max(cx1, 0):min(cx2, w)]
        if patch.size == 0:
            return float("nan")
        return float(np.median(patch))

    def update_scale(self, inv_depth: float, d_pinhole: Optional[float]):
        """Update scale factor k = d_pinhole * inv_depth using reliable observations."""
        if (d_pinhole is not None and
            inv_depth is not None and
            inv_depth > 1e-5 and
            not math.isnan(inv_depth) and
            not math.isnan(d_pinhole) and
            1.0 < d_pinhole < 100.0):
            self._k.append(float(d_pinhole * inv_depth))

    def metric_distance(self, inv_depth: float) -> Optional[float]:
        """Convert relative inverse depth into estimated metric distance in meters."""
        if len(self._k) < 3 or inv_depth is None or inv_depth <= 1e-5 or math.isnan(inv_depth):
            return None
        scale_k = float(np.median(self._k))
        dist = scale_k / inv_depth
        return float(dist) if 0.5 < dist < 200.0 else None

    @staticmethod
    def colorize(depth_map: np.ndarray) -> np.ndarray:
        """Render relative inverse depth into a normalized colorized heatmap."""
        d_min, d_max = depth_map.min(), depth_map.max()
        if d_max - d_min > 1e-5:
            norm = (depth_map - d_min) / (d_max - d_min)
        else:
            norm = np.zeros_like(depth_map)
        uint8_map = (norm * 255).astype(np.uint8)
        return cv2.applyColorMap(uint8_map, cv2.COLORMAP_INFERNO)
