"""Unified Autonomous Driving Perception Stack:
YOLO Object Detection + Multi-Object Tracking (ByteTrack / BoT-SORT / DeepSORT)
+ MiDaS Relative/Metric Depth Estimation
+ Classical / Segmentation Lane Detection
+ Collision Risk Assessment & Emergency Brake Triggering
"""
import time
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .depth import MidasDepth, focal_from_hfov, pinhole_distance
from .lane_classical import ClassicalLaneDetector


class PerceptionStack:
    """Full perception pipeline combining detection, tracking, depth, and lane understanding."""
    def __init__(
        self,
        weights: str = "yolo11s.pt",
        tracker: str = "bytetrack.yaml",
        depth: bool = True,
        lanes: str = "classical",
        imgsz: int = 640,
        conf: float = 0.3,
        focal_px: Optional[float] = None,
        hfov_deg: float = 90.0,
        show_depth_pip: bool = False,
        device: Optional[str] = None
    ):
        from ultralytics import YOLO

        self.model = YOLO(weights, task="detect")
        self.tracker = tracker
        self.imgsz = imgsz
        self.conf = conf
        self.device = device
        self.focal_px = focal_px
        self.hfov_deg = hfov_deg
        self.show_depth_pip = show_depth_pip

        self.depth = MidasDepth(device=device) if depth else None

        self.lanes = None
        if lanes == "classical":
            self.lanes = ClassicalLaneDetector()
        elif lanes == "seg":
            from .lane_segmentation import RoadSegmenter
            self.lanes = RoadSegmenter(device=device)
        self.lane_mode = lanes

        # Track history for motion trails (id -> deque of (cx, cy))
        self.track_history = defaultdict(lambda: deque(maxlen=25))

    def __call__(self, frame: np.ndarray) -> Tuple[np.ndarray, List[dict], Dict[str, float]]:
        h, w = frame.shape[:2]
        focal = self.focal_px or focal_from_hfov(w, self.hfov_deg)
        timing: Dict[str, float] = {}

        # 1. YOLO Detection & Tracking
        t0 = time.perf_counter()
        kw = dict(
            persist=True,
            tracker=self.tracker,
            imgsz=self.imgsz,
            conf=self.conf,
            verbose=False
        )
        if self.device is not None:
            kw["device"] = self.device

        res = self.model.track(frame, **kw)[0]
        timing["detect_track_ms"] = (time.perf_counter() - t0) * 1e3

        # 2. Monocular Depth Estimation
        depth_map = None
        if self.depth is not None:
            t0 = time.perf_counter()
            depth_map = self.depth.predict(frame)
            timing["depth_ms"] = (time.perf_counter() - t0) * 1e3

        # 3. Object Distance Estimation & Association
        dets: List[dict] = []
        b = res.boxes
        if b is not None and len(b):
            xyxy = b.xyxy.cpu().numpy()
            cls = b.cls.int().cpu().numpy()
            conf = b.conf.cpu().numpy()
            ids = b.id.int().cpu().numpy() if b.id is not None else [-1] * len(cls)

            for box, c, p, i in zip(xyxy, cls, conf, ids):
                name = res.names[int(c)]
                bbox_h = box[3] - box[1]
                d_pin = pinhole_distance(bbox_h, name, focal)
                d_mid = None

                if depth_map is not None:
                    inv = self.depth.box_inv_depth(depth_map, box)
                    self.depth.update_scale(inv, d_pin)
                    d_mid = self.depth.metric_distance(inv)

                # Store track centroid history for trajectory visualization
                if int(i) >= 0:
                    cx = int((box[0] + box[2]) / 2.0)
                    cy = int(box[3])  # bottom center of the bounding box
                    self.track_history[int(i)].append((cx, cy))

                dets.append({
                    "id": int(i),
                    "cls": name,
                    "conf": float(p),
                    "xyxy": [float(v) for v in box],
                    "dist_pinhole_m": d_pin,
                    "dist_midas_m": d_mid,
                })

        # 4. Lane Detection
        t0 = time.perf_counter()
        out = frame.copy()
        lane_offset = None
        if self.lane_mode == "classical" and self.lanes is not None:
            lane_res = self.lanes(frame)
            out = lane_res.overlay
            lane_offset = lane_res.offset_m
        elif self.lane_mode == "seg" and self.lanes is not None:
            road_mask = self.lanes.road_mask(frame)
            out = self.lanes.overlay(frame, road_mask)
        timing["lanes_ms"] = (time.perf_counter() - t0) * 1e3

        # 5. Render Detections, Distances, and Motion Trails
        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d["xyxy"]]
            dist = d["dist_midas_m"] or d["dist_pinhole_m"]

            # Choose color based on distance
            if dist is not None and dist < 8.0:
                color = (0, 0, 255)      # Red: Critical danger
            elif dist is not None and dist < 15.0:
                color = (0, 215, 255)    # Yellow: Warning
            else:
                color = (0, 255, 0)      # Green: Safe

            # Draw bounding box
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            # Label text
            dist_str = f" {dist:.1f}m" if dist else ""
            tag = f"#{d['id']} {d['cls']}{dist_str}"
            cv2.putText(out, tag, (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Draw trajectory trail
            tid = d["id"]
            if tid in self.track_history and len(self.track_history[tid]) > 1:
                pts = np.array(self.track_history[tid], np.int32).reshape((-1, 1, 2))
                cv2.polylines(out, [pts], isClosed=False, color=color, thickness=2)

        # 6. Safety check: Nearest in ego-vehicle path
        near = self.nearest_in_path(dets, w, h)
        if near is not None:
            if near < 8.0:
                # Big flashing emergency brake warning banner
                cv2.rectangle(out, (0, 0), (w, 44), (0, 0, 200), -1)
                cv2.putText(out, f"EMERGENCY BRAKE: OBSTACLE AT {near:.1f}m",
                            (int(w * 0.15), 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
            elif near < 15.0:
                cv2.rectangle(out, (0, 0), (w, 36), (0, 165, 255), -1)
                cv2.putText(out, f"WARNING: OBSTACLE AHEAD AT {near:.1f}m",
                            (int(w * 0.2), 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)

        # 7. Telemetry HUD
        timing["total_ms"] = sum(timing.values())
        fps = 1000.0 / max(timing["total_ms"], 1e-6)
        cv2.putText(out, f"{fps:.1f} FPS | Latency: {timing['total_ms']:.1f}ms",
                    (10, 26 if near is None else 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # 8. Optional Picture-in-Picture Depth Map Inset
        if self.show_depth_pip and depth_map is not None and self.depth is not None:
            color_depth = self.depth.colorize(depth_map)
            pip_w, pip_h = int(w * 0.28), int(h * 0.28)
            pip_resized = cv2.resize(color_depth, (pip_w, pip_h))
            # Place in top-right corner with a border
            x_start = w - pip_w - 10
            y_start = 10
            out[y_start:y_start + pip_h, x_start:x_start + pip_w] = pip_resized
            cv2.rectangle(out, (x_start, y_start), (x_start + pip_w, y_start + pip_h), (255, 255, 255), 2)
            cv2.putText(out, "MiDaS Depth", (x_start + 6, y_start + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        return out, dets, timing

    @staticmethod
    def nearest_in_path(dets: List[dict], w: int, h: int, band: float = 0.45) -> Optional[float]:
        """Nearest distance (m) of an obstacle whose bounding box center falls within ego corridor."""
        best: Optional[float] = None
        for d in dets:
            x1, y1, x2, y2 = d["xyxy"]
            cx = (x1 + x2) / 2.0
            # Corridor check: horizontal distance from image center
            if abs(cx - w / 2.0) > band * (w / 2.0):
                continue
            dist = d["dist_midas_m"] or d["dist_pinhole_m"]
            if dist is not None and (best is None or dist < best):
                best = dist
        return best
