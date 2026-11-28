"""Generate a realistic synthetic dashcam video clip with lane lines, vehicles, and pedestrians.

Allows end-to-end testing of detection, tracking, depth, and lane estimation
without needing to download a large multi-gigabyte dataset first.
"""
import argparse
import math
import os

import cv2
import numpy as np


def create_sample_drive_video(out_path: str = "data/sample_drive.mp4", num_frames: int = 120, w: int = 960, h: int = 540):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, 20.0, (w, h))

    print(f"Generating synthetic dashcam driving video ({num_frames} frames) -> {out_path}...")

    # Vehicle object positions (simulated world)
    # Lead car in ego lane moving forward
    lead_car_dist = 35.0  # starts at 35m, brakes and closes in to 6m
    # NPC car in adjacent left lane
    adj_car_x = int(0.25 * w)

    for i in range(num_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        # 1. Sky & Ground
        horizon = int(h * 0.48)
        frame[:horizon, :] = (210, 160, 110)  # Pale blue sky
        frame[horizon:, :] = (50, 50, 50)     # Asphalt road

        # Road shoulders / grass
        cv2.fillPoly(frame, [np.array([(0, horizon), (int(w * 0.15), horizon), (0, h)], np.int32)], (35, 75, 30))
        cv2.fillPoly(frame, [np.array([(int(w * 0.85), horizon), (w, horizon), (w, h)], np.int32)], (35, 75, 30))

        # 2. Road Lane Markings
        # Center dashed line (animated dashed effect)
        lane_vanish_x = int(w * 0.50)
        lane_vanish_y = horizon

        # Left lane boundary (solid white)
        cv2.line(frame, (int(w * 0.22), h), (lane_vanish_x - 30, lane_vanish_y), (255, 255, 255), 8)

        # Right lane boundary (solid yellow)
        cv2.line(frame, (int(w * 0.78), h), (lane_vanish_x + 30, lane_vanish_y), (0, 215, 255), 8)

        # Dashed lane markings
        dash_offset = (i * 12) % 60
        for y_dash in range(horizon + 20 + dash_offset, h, 60):
            progress = (y_dash - horizon) / (h - horizon)
            curr_x = int(lane_vanish_x + (progress ** 1.3) * (w * 0.48 - lane_vanish_x))
            cv2.line(frame, (curr_x, y_dash), (curr_x, min(y_dash + 25, h)), (255, 255, 255), max(2, int(6 * progress)))

        # 3. Lead vehicle in front (approaching)
        # In frames 60-100, vehicle gets closer to trigger obstacle braking (<8m)
        if i > 40:
            lead_car_dist = max(5.5, lead_car_dist - 0.55)
        scale = 30.0 / max(lead_car_dist, 1.0)
        car_w = int(120 * scale)
        car_h = int(90 * scale)
        car_cx = int(w * 0.50 + math.sin(i * 0.05) * 15)
        car_bottom = int(horizon + (h - horizon) * min(0.92, 0.45 + (35.0 - lead_car_dist) / 45.0))
        car_top = car_bottom - car_h
        car_left = car_cx - car_w // 2
        car_right = car_cx + car_w // 2

        # Draw car body (red sedan)
        cv2.rectangle(frame, (car_left, car_top + car_h // 3), (car_right, car_bottom), (0, 0, 180), -1)
        # Car roof
        roof_left = car_left + car_w // 6
        roof_right = car_right - car_w // 6
        cv2.rectangle(frame, (roof_left, car_top), (roof_right, car_top + car_h // 3), (0, 0, 140), -1)
        # Rear windshield
        cv2.rectangle(frame, (roof_left + 4, car_top + 4), (roof_right - 4, car_top + car_h // 3 - 2), (80, 80, 80), -1)
        # Tail lights
        light_w = max(4, int(15 * scale))
        light_h = max(2, int(8 * scale))
        cv2.rectangle(frame, (car_left + 4, car_top + car_h // 2), (car_left + 4 + light_w, car_top + car_h // 2 + light_h), (0, 0, 255), -1)
        cv2.rectangle(frame, (car_right - 4 - light_w, car_top + car_h // 2), (car_right - 4, car_top + car_h // 2 + light_h), (0, 0, 255), -1)
        # License plate
        cv2.rectangle(frame, (car_cx - 15, car_bottom - 12), (car_cx + 15, car_bottom - 2), (240, 240, 240), -1)

        # 4. Pedestrian on right side
        ped_x = int(w * 0.82 - i * 0.8)
        ped_y = int(horizon + (h - horizon) * 0.4)
        ped_h = 45
        ped_w = 16
        # Head
        cv2.circle(frame, (ped_x + ped_w // 2, ped_y), 6, (190, 190, 240), -1)
        # Body
        cv2.rectangle(frame, (ped_x, ped_y + 6), (ped_x + ped_w, ped_y + ped_h), (40, 40, 180), -1)

        writer.write(frame)

    writer.release()
    print(f"Generated {num_frames} frames successfully: {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sample_drive.mp4", help="Path to output synthetic video")
    ap.add_argument("--frames", type=int, default=120, help="Number of frames to generate")
    a = ap.parse_args()
    create_sample_drive_video(a.out, a.frames)
