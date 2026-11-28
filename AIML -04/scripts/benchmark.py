"""Step 6: Latency, FPS, and Accuracy Benchmarking: PyTorch (.pt) vs ONNX (.onnx) vs TensorRT (.engine)."""
import argparse
import glob
import json
import os
import time

import numpy as np
from ultralytics import YOLO


def generate_synthetic_inputs(n: int, imgsz: int):
    """Generate synthetic image tensors for benchmarking when image dataset is unavailable."""
    for _ in range(n):
        yield np.random.randint(0, 256, (imgsz, imgsz, 3), dtype=np.uint8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True,
                    help="Model weights to benchmark, e.g. best.pt best.onnx best.engine")
    ap.add_argument("--images", default=None, help="Folder of test images (optional; uses synthetic images if omitted)")
    ap.add_argument("--n", type=int, default=150, help="Number of benchmark iterations")
    ap.add_argument("--imgsz", type=int, default=640, help="Inference image resolution")
    ap.add_argument("--warmup", type=int, default=25, help="Number of warm-up iterations")
    ap.add_argument("--data", default=None, help="Dataset YAML (e.g. kitti.yaml) to evaluate validation mAP50-95")
    ap.add_argument("--device", default=None, help="Device to run on (e.g. 0, cpu)")
    ap.add_argument("--out-json", default="outputs/benchmark.json", help="Path to save benchmark JSON")
    ap.add_argument("--out-md", default="docs/benchmark_results.md", help="Path to save markdown summary")
    ap.add_argument("--wandb", action="store_true", help="Log benchmark table to Weights & Biases")
    ap.add_argument("--project", default="driving-perception", help="W&B project name")
    a = ap.parse_args()

    # Gather test samples
    paths = []
    if a.images and os.path.exists(a.images):
        paths = sorted(glob.glob(os.path.join(a.images, "*.[jp][pn]g")))[: a.n]

    use_synthetic = len(paths) == 0
    if use_synthetic:
        print(f"Using {a.n} synthetic {a.imgsz}x{a.imgsz} frames for throughput benchmarking.")
        samples = list(generate_synthetic_inputs(a.n, a.imgsz))
    else:
        print(f"Using {len(paths)} real images from {a.images}.")
        samples = [cv2_path for cv2_path in paths]

    rows = []
    baseline_fps = None

    print(f"\n================ Model Inference Benchmark ================")
    print(f"Target images/iterations: {len(samples)} | Warmup: {a.warmup} | Resolution: {a.imgsz}x{a.imgsz}\n")

    for w in a.weights:
        if not os.path.exists(w):
            print(f"Warning: Model file not found: {w}; skipping.")
            continue

        file_size_mb = os.path.getsize(w) / (1024 * 1024)
        print(f"--- Benchmarking: {os.path.basename(w)} ({file_size_mb:.2f} MB) ---")

        kw = {"task": "detect"}
        model = YOLO(w, **kw)

        # Warm-up phase
        warmup_samples = samples[: min(a.warmup, len(samples))]
        for s in warmup_samples:
            model.predict(s, imgsz=a.imgsz, verbose=False, device=a.device)

        inf_times, e2e_times = [], []

        for s in samples:
            t0 = time.perf_counter()
            res = model.predict(s, imgsz=a.imgsz, verbose=False, device=a.device)[0]
            t_e2e = (time.perf_counter() - t0) * 1e3
            e2e_times.append(t_e2e)
            inf_times.append(res.speed.get("inference", t_e2e))

        mean_inf = float(np.mean(inf_times))
        p50_e2e = float(np.percentile(e2e_times, 50))
        p95_e2e = float(np.percentile(e2e_times, 95))
        p99_e2e = float(np.percentile(e2e_times, 99))
        mean_e2e = float(np.mean(e2e_times))
        fps = 1000.0 / max(mean_e2e, 1e-6)

        if baseline_fps is None:
            baseline_fps = fps
        speedup = fps / max(baseline_fps, 1e-6)

        row = {
            "model": os.path.basename(w),
            "size_mb": round(file_size_mb, 2),
            "inference_ms": round(mean_inf, 2),
            "mean_e2e_ms": round(mean_e2e, 2),
            "p50_ms": round(p50_e2e, 2),
            "p95_ms": round(p95_e2e, 2),
            "fps": round(fps, 1),
            "speedup": f"{speedup:.2f}x"
        }

        # Optional mAP evaluation on dataset
        if a.data:
            print(f"  Computing validation mAP for {os.path.basename(w)}...")
            try:
                val_res = YOLO(w, task="detect").val(data=a.data, imgsz=a.imgsz, batch=1, verbose=False, device=a.device)
                row["mAP50"] = round(float(val_res.box.map50), 4)
                row["mAP50-95"] = round(float(val_res.box.map), 4)
            except Exception as e:
                print(f"  Validation metric calculation skipped: {e}")

        rows.append(row)
        print(f"  Results: Inference={mean_inf:.1f}ms | End-to-End={mean_e2e:.1f}ms | FPS={fps:.1f} ({speedup:.2f}x)\n")

    # Display results table
    print("\n================ Benchmark Summary Table ================")
    headers = ["Model", "Size (MB)", "Inference (ms)", "E2E (ms)", "P95 (ms)", "FPS", "Speedup"]
    if a.data and any("mAP50-95" in r for r in rows):
        headers += ["mAP50", "mAP50-95"]

    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        line = [
            r["model"],
            str(r["size_mb"]),
            str(r["inference_ms"]),
            str(r["mean_e2e_ms"]),
            str(r["p95_ms"]),
            str(r["fps"]),
            r["speedup"]
        ]
        if "mAP50" in r:
            line += [str(r.get("mAP50", "-")), str(r.get("mAP50-95", "-"))]
        print("| " + " | ".join(line) + " |")

    # Save to JSON
    os.makedirs(os.path.dirname(a.out_json) or ".", exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved benchmark metrics JSON to: {a.out_json}")

    # Save to Markdown
    os.makedirs(os.path.dirname(a.out_md) or ".", exist_ok=True)
    with open(a.out_md, "w") as f:
        f.write("# Inference Latency & Optimization Benchmark\n\n")
        f.write("Comparison of PyTorch baseline, ONNX export, and TensorRT FP16 engine.\n\n")
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("|" + "|".join(["---"] * len(headers)) + "|\n")
        for r in rows:
            line = [
                f"`{r['model']}`",
                str(r["size_mb"]),
                str(r["inference_ms"]),
                str(r["mean_e2e_ms"]),
                str(r["p95_ms"]),
                f"**{r['fps']}**",
                f"**{r['speedup']}**"
            ]
            if "mAP50" in r:
                line += [str(r.get("mAP50", "-")), str(r.get("mAP50-95", "-"))]
            f.write("| " + " | ".join(line) + " |\n")
        f.write("\n")
    print(f"Saved benchmark report to: {a.out_md}")

    # Optional W&B logging
    if a.wandb and rows:
        try:
            import wandb
            print("Logging benchmark table to Weights & Biases...")
            run = wandb.init(project=a.project, name="export-benchmark")
            cols = list(rows[0].keys())
            data = [[r[k] for k in cols] for r in rows]
            run.log({"benchmark_table": wandb.Table(columns=cols, data=data)})
            run.finish()
            print("Logged to Weights & Biases successfully.")
        except Exception as e:
            print(f"W&B logging failed: {e}")
