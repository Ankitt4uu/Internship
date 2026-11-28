"""Classical (OpenCV) lane detection: colour + Canny edges -> ROI -> Hough -> left/right line fit.

Includes:
- Dynamic colour masking (white + yellow) in HLS colour space
- Region of interest (ROI) trapezoid filtering
- Hough Line Transform with slope segregation
- 1st-order polynomial line fitting with exponential moving average (EMA) temporal smoothing
- Ego-lane lateral offset calculation (meters from center)
- Crossover validation and lane departure warning
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

Line = Tuple[int, int, int, int]  # x1, y1, x2, y2


@dataclass
class LaneResult:
    left: Optional[Line]
    right: Optional[Line]
    mask: np.ndarray          # uint8 {0,1}: polygon between the two lane lines (ego lane)
    overlay: np.ndarray       # BGR frame with lanes and telemetry drawn
    offset_m: Optional[float] # Lateral distance from lane center in meters (+ = right, - = left)
    lane_width_px: Optional[float] # Width of detected lane at bottom of frame in pixels


def roi_polygon(w: int, h: int, top: float = 0.60) -> np.ndarray:
    """Trapezoid region of interest covering the road ahead of the ego vehicle."""
    return np.array(
        [[(int(0.05 * w), h),
          (int(0.42 * w), int(top * h)),
          (int(0.58 * w), int(top * h)),
          (int(0.95 * w), h)]], np.int32)


def _fit_line(segments, h: int, y_top: int) -> Optional[Line]:
    """Fit a single line x = m*y + b through a set of line segments."""
    if not segments:
        return None
    xs, ys = [], []
    for x1, y1, x2, y2 in segments:
        xs += [x1, x2]
        ys += [y1, y2]
    if len(set(ys)) < 2:
        return None
    try:
        m, b = np.polyfit(ys, xs, 1)  # x = m*y + b (numerically stable for steep lines)
        x_bottom = int(m * h + b)
        x_top = int(m * y_top + b)
        return x_bottom, h, x_top, y_top
    except (np.linalg.LinAlgError, ValueError):
        return None


class ClassicalLaneDetector:
    """Classical computer vision lane detection pipeline."""
    def __init__(self, roi_top: float = 0.60, smooth: float = 0.7, standard_lane_width_m: float = 3.7):
        self.roi_top = roi_top
        self.smooth = smooth  # EMA weight on previous frame (0 = no temporal smoothing)
        self.standard_lane_width_m = standard_lane_width_m
        self._prev_left: Optional[np.ndarray] = None
        self._prev_right: Optional[np.ndarray] = None

    def _ema(self, prev: Optional[np.ndarray], new: Optional[Line]) -> Optional[np.ndarray]:
        if new is None:
            return None if prev is None else prev
        new_arr = np.array(new, dtype=float)
        if prev is None:
            return new_arr
        return self.smooth * prev + (1.0 - self.smooth) * new_arr

    def __call__(self, frame: np.ndarray) -> LaneResult:
        h, w = frame.shape[:2]
        y_top = int(self.roi_top * h)

        # 1. Edge detection via Gaussian blur + Canny
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        edges = cv2.Canny(gray, 50, 150)

        # 2. Colour filtering for white and yellow road markings in HLS
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        white = cv2.inRange(hls, (0, 180, 0), (255, 255, 255))
        yellow = cv2.inRange(hls, (15, 60, 80), (38, 255, 255))
        colour_mask = cv2.bitwise_or(white, yellow)
        colour_edges = cv2.Canny(colour_mask, 50, 150)

        # 3. Combine edge cues
        combined = cv2.bitwise_or(edges, colour_edges)

        # 4. Apply trapezoid ROI mask
        roi = np.zeros_like(combined)
        cv2.fillPoly(roi, roi_polygon(w, h, self.roi_top), 255)
        combined = cv2.bitwise_and(combined, roi)

        # 5. Probabilistic Hough Transform
        lines = cv2.HoughLinesP(
            combined,
            rho=1,
            theta=np.pi / 180,
            threshold=25,
            minLineLength=int(0.04 * h),
            maxLineGap=int(0.15 * h)
        )

        left_seg, right_seg = [], []
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                # Drop near-horizontal lines (slope magnitude < 0.35)
                if abs(slope) < 0.35 or abs(slope) > 10.0:
                    continue
                mid_x = (x1 + x2) / 2.0
                # Left lane should have negative slope and be on left half
                if slope < 0 and mid_x < 0.55 * w:
                    left_seg.append((x1, y1, x2, y2))
                # Right lane should have positive slope and be on right half
                elif slope > 0 and mid_x > 0.45 * w:
                    right_seg.append((x1, y1, x2, y2))

        # 6. Fit lines & apply exponential temporal smoothing
        raw_left = _fit_line(left_seg, h, y_top)
        raw_right = _fit_line(right_seg, h, y_top)

        # Crossover validation: left lane must be to the left of right lane
        if raw_left and raw_right:
            if raw_left[0] >= raw_right[0] or raw_left[2] >= raw_right[2]:
                # Inconsistent geometry; keep previous or drop weaker
                if len(left_seg) > len(right_seg):
                    raw_right = None
                else:
                    raw_left = None

        self._prev_left = self._ema(self._prev_left, raw_left)
        self._prev_right = self._ema(self._prev_right, raw_right)

        left = tuple(int(v) for v in self._prev_left) if self._prev_left is not None else None
        right = tuple(int(v) for v in self._prev_right) if self._prev_right is not None else None

        # Sanity check on smoothed lines
        if left and right and (left[0] >= right[0] or left[2] >= right[2]):
            self._prev_left = None
            self._prev_right = None
            left, right = None, None

        # 7. Compute ego lane polygon, lane width, and lateral offset
        mask = np.zeros((h, w), np.uint8)
        overlay = frame.copy()
        offset_m: Optional[float] = None
        lane_width_px: Optional[float] = None

        if left and right:
            poly = np.array([[(left[0], left[1]), (left[2], left[3]),
                              (right[2], right[3]), (right[0], right[1])]], np.int32)
            cv2.fillPoly(mask, poly, 1)

            # Translucent green ego-lane fill
            tint = overlay.copy()
            cv2.fillPoly(tint, poly, (0, 200, 0))
            overlay = cv2.addWeighted(tint, 0.25, overlay, 0.75, 0)

            # Lateral offset computation
            lane_center_px = (left[0] + right[0]) / 2.0
            car_center_px = w / 2.0
            lane_width_px = float(abs(right[0] - left[0]))
            if lane_width_px > 10:
                meters_per_pixel = self.standard_lane_width_m / lane_width_px
                offset_m = float((car_center_px - lane_center_px) * meters_per_pixel)

        # Draw lane boundary lines
        if left:
            cv2.line(overlay, (left[0], left[1]), (left[2], left[3]), (0, 255, 0), 4)
        if right:
            cv2.line(overlay, (right[0], right[1]), (right[2], right[3]), (0, 255, 0), 4)

        # Draw lane telemetry HUD
        if offset_m is not None:
            direction = "Centered" if abs(offset_m) < 0.2 else ("Right" if offset_m > 0 else "Left")
            color = (0, 255, 0) if abs(offset_m) < 0.4 else (0, 165, 255)
            text = f"Lane: {abs(offset_m):.2f}m {direction}"
            cv2.putText(overlay, text, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        return LaneResult(left, right, mask, overlay, offset_m, lane_width_px)

    def reset(self):
        """Reset temporal EMA memory."""
        self._prev_left = None
        self._prev_right = None
