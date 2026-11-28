"""Step 6: Export trained YOLO PyTorch weights (.pt) to ONNX (.onnx) and TensorRT (.engine)."""
import argparse
import os
import sys
from pathlib import Path

from ultralytics import YOLO


def detect_default_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
    except ImportError:
        pass
    return "cpu"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Path to input PyTorch checkpoint (e.g. best.pt)")
    ap.add_argument("--formats", nargs="+", default=["onnx", "engine"],
                    choices=["onnx", "engine", "openvino", "torchscript"],
                    help="Target export formats")
    ap.add_argument("--imgsz", type=int, default=640, help="Export input resolution")
    ap.add_argument("--half", action="store_true", default=True, help="Enable FP16 half-precision optimization")
    ap.add_argument("--device", default=None, help="Device to use for export (default: 0 if cuda else cpu)")
    ap.add_argument("--dynamic", action="store_true", help="Enable dynamic input shape for ONNX")
    ap.add_argument("--simplify", action="store_true", default=True, help="Run ONNX-Simplifier")
    a = ap.parse_args()

    if not os.path.exists(a.weights):
        print(f"Error: Weights file not found: {a.weights}")
        sys.exit(1)

    device = a.device or detect_default_device()
    print(f"\n================ Exporting Model: {a.weights} ================")
    print(f"Target formats: {a.formats}")
    print(f"Resolution:     {a.imgsz}x{a.imgsz}")
    print(f"FP16 Half:      {a.half}")
    print(f"Device:         {device}\n")

    model = YOLO(a.weights)
    exported_paths = {}

    for fmt in a.formats:
        print(f"--- Exporting to {fmt.upper()} ---")
        try:
            export_kw = {
                "format": fmt,
                "imgsz": a.imgsz,
                "half": a.half,
                "device": device if fmt == "engine" else (device if device != "cpu" else None),
                "simplify": a.simplify,
                "dynamic": a.dynamic,
            }
            # Clean up None values
            export_kw = {k: v for k, v in export_kw.items() if v is not None}

            out_path = model.export(**export_kw)
            out_path_str = str(out_path)
            file_size_mb = os.path.getsize(out_path_str) / (1024 * 1024)
            exported_paths[fmt] = out_path_str
            print(f"Successfully exported {fmt.upper()}: {out_path_str} ({file_size_mb:.2f} MB)")
        except Exception as e:
            print(f"Export to {fmt} failed: {e}")
            if fmt == "engine" and device == "cpu":
                print("Note: TensorRT (.engine) export requires an NVIDIA GPU with CUDA and TensorRT installed.")

    print("\n================ Export Summary ================")
    for fmt, p in exported_paths.items():
        print(f"  {fmt.upper():10s}: {p}")
    print("\nNext step: Run latency and throughput benchmarks with:")
    weights_arg = " ".join([str(a.weights)] + [str(p) for p in exported_paths.values()])
    print(f"  python scripts/benchmark.py --weights {weights_arg} --n 100")
