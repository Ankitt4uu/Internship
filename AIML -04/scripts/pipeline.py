"""Run the full autonomous driving perception stack on a video or image sequence.
Exports an annotated MP4 video with detections, tracking IDs, distances, ego lane, and safety warnings.
Optionally logs results to Weights & Biases.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from perception_stack import PerceptionStack


def frame_generator(src: str):
    """Generate frames from a folder of images, video file, or live webcam."""
    if os.path.isdir(src):
        img_paths = sorted(glob.glob(os.path.join(src, "*.[jp][pn]g")))
        for p in img_paths:
            img = cv2.imread(p)
            if img is not None:
                yield img
    else:
        cam_id = int(src) if src.isdigit() else src
        cap = cv2.VideoCapture(cam_id)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video source: {src}")
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield frame
        cap.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="Path to video file, image folder, or camera index (0, 1)")
    ap.add_argument("--weights", default="yolo11s.pt", help="Path to model weights (.pt, .onnx, or .engine)")
    ap.add_argument("--tracker", default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"],
                    help="Multi-object tracking algorithm")
    ap.add_argument("--out", default="outputs/demo.mp4", help="Path to save output annotated video")
    ap.add_argument("--lanes", default="classical", choices=["classical", "seg", "none"], help="Lane detection mode")
    ap.add_argument("--no-depth", action="store_true", help="Disable MiDaS monocular depth estimation")
    ap.add_argument("--show-depth-pip", action="store_true", help="Display depth heatmap in picture-in-picture corner")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size")
    ap.add_argument("--hfov", type=float, default=90.0, help="Camera horizontal FOV in degrees")
    ap.add_argument("--focal", type=float, default=None, help="Camera focal length in pixels (e.g. KITTI ~721)")
    ap.add_argument("--fps", type=float, default=20.0, help="Frame rate for output video")
    ap.add_argument("--max-frames", type=int, default=0, help="Max frames to process (0 = all)")
    ap.add_argument("--device", default=None, help="Device to run on (e.g. 0, cpu)")
    ap.add_argument("--wandb", action="store_true", help="Log output video and statistics to Weights & Biases")
    ap.add_argument("--project", default="driving-perception", help="W&B project name")
    ap.add_argument("--name", default="perception-demo", help="W&B run name")
    a = ap.parse_args()

    print(f"Initializing Perception Stack (weights={a.weights}, tracker={a.tracker}, lanes={a.lanes}, depth={not a.no_depth})...")
    stack = PerceptionStack(
        weights=a.weights,
        tracker=a.tracker,
        depth=not a.no_depth,
        lanes=a.lanes,
        imgsz=a.imgsz,
        focal_px=a.focal,
        hfov_deg=a.hfov,
        show_depth_pip=a.show_depth_pip,
        device=a.device
    )

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    writer = None
    timings = []
    log_data = []

    print(f"Processing source: {a.source} -> {a.out}")
    t_start = time.time()
    for frame_idx, frame in enumerate(frame_generator(a.source)):
        if a.max_frames and frame_idx >= a.max_frames:
            break

        out_frame, dets, t = stack(frame)

        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            h, w = out_frame.shape[:2]
            writer = cv2.VideoWriter(a.out, fourcc, a.fps, (w, h))

        writer.write(out_frame)

        # Skip warm-up frame for timing averages
        if frame_idx >= 3:
            timings.append(t)

        log_data.append({
            "frame": frame_idx,
            "detections": dets,
            "timing_ms": t
        })

        if (frame_idx + 1) % 50 == 0:
            print(f"  Processed {frame_idx + 1} frames...")

    if writer is not None:
        writer.release()

    total_time = time.time() - t_start
    num_frames = len(log_data)
    print(f"\nProcessing complete: {num_frames} frames in {total_time:.2f}s ({num_frames / max(total_time, 1e-5):.1f} FPS)")

    if timings:
        avg_timings = {k: float(np.mean([item[k] for item in timings])) for k in timings[0]}
        print("\nLatency Breakdown (ms):")
        for k, v in avg_timings.items():
            print(f"  {k:18s}: {v:6.2f} ms")
        print(f"  Effective Pipeline FPS: {1000.0 / avg_timings['total_ms']:.1f} FPS")

    # Save JSON detections log
    json_path = os.path.splitext(a.out)[0] + "_detections.json"
    with open(json_path, "w") as f:
        json.dump(log_data, f, indent=2)
    print(f"Saved detection logs to: {json_path}")
    print(f"Saved annotated video to: {a.out}")

    # Weights & Biases logging
    if a.wandb:
        try:
            import wandb
            print("\nLogging demo video and metrics to Weights & Biases...")
            run = wandb.init(project=a.project, name=a.name)
            run.log({
                "demo_video": wandb.Video(a.out, format="mp4", caption="Perception Stack Demo"),
                "total_frames": num_frames,
                "pipeline_fps": 1000.0 / avg_timings["total_ms"] if timings else 0.0,
                "latency_breakdown_ms": avg_timings if timings else {}
            })
            run.finish()
            print("Successfully uploaded run to W&B.")
        except Exception as e:
            print(f"W&B logging failed: {e}")
