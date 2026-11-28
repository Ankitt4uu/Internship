"""Step 1: Explore labels, class balance, and bounding-box distributions for KITTI or BDD100K."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def find_label_dir(img_dir: str) -> Path:
    """Resolve the label directory corresponding to an images directory reliably across OSes."""
    p = Path(img_dir)
    # 1. Check if 'images' is a component of the path and replace with 'labels'
    parts = list(p.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            cand = Path(*parts)
            if cand.exists():
                return cand

    # 2. String substitution fallbacks
    cand = Path(str(p).replace("/images", "/labels").replace("\\images", "\\labels"))
    if cand.exists():
        return cand

    # 3. Sibling or parent / labels
    cand = p.parent / "labels" / p.name
    if cand.exists():
        return cand

    return p.parent / "labels"


def analyze_split(img_dir: str, names: dict):
    lbl_dir = find_label_dir(img_dir)
    class_counts = Counter()
    box_sizes = {"small": 0, "medium": 0, "large": 0}
    aspect_ratios = []
    box_areas = []
    n_images = 0
    n_empty_images = 0

    if not lbl_dir.exists():
        print(f"Warning: Label directory not found at {lbl_dir}")
        return {
            "class_counts": class_counts,
            "total_images": 0,
            "empty_images": 0,
            "total_boxes": 0,
            "box_sizes": box_sizes,
            "aspect_ratios": [],
            "box_areas": []
        }

    label_files = list(lbl_dir.glob("*.txt"))
    n_images = len(label_files)

    for f in label_files:
        lines = [l.strip() for l in f.read_text().splitlines() if l.strip()]
        if not lines:
            n_empty_images += 1
            continue
        for line in lines:
            parts = line.split()
            cls_id = int(parts[0])
            cls_name = names.get(cls_id, f"class_{cls_id}")
            class_counts[cls_name] += 1

            if len(parts) >= 5:
                w_norm = float(parts[3])
                h_norm = float(parts[4])
                area_norm = w_norm * h_norm
                box_areas.append(area_norm)
                if h_norm > 1e-4:
                    aspect_ratios.append(w_norm / h_norm)

                # Normalized COCO size approximations (assuming 640x640 equivalent)
                area_px = area_norm * (640 * 640)
                if area_px < 32 * 32:
                    box_sizes["small"] += 1
                elif area_px < 96 * 96:
                    box_sizes["medium"] += 1
                else:
                    box_sizes["large"] += 1

    return {
        "class_counts": class_counts,
        "total_images": n_images,
        "empty_images": n_empty_images,
        "total_boxes": sum(class_counts.values()),
        "box_sizes": box_sizes,
        "aspect_ratios": aspect_ratios,
        "box_areas": box_areas
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="kitti.yaml", help="Path or name of dataset yaml (e.g. kitti.yaml, bdd100k.yaml)")
    ap.add_argument("--out-fig", default="docs/class_balance.png", help="Output path for class balance bar plot")
    ap.add_argument("--out-json", default="docs/dataset_summary.json", help="Output path for dataset summary JSON")
    ap.add_argument("--out-md", default="docs/dataset_summary.md", help="Output path for dataset summary Markdown")
    a = ap.parse_args()

    from ultralytics.data.utils import check_det_dataset
    d = check_det_dataset(a.data)
    names = d["names"]
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}

    splits = [s for s in ["train", "val", "test"] if s in d and d[s]]
    stats = {}

    print(f"\n================ Dataset Exploration: {a.data} ================")
    print(f"Dataset root: {d.get('path', 'N/A')}")
    print(f"Classes ({len(names)}): {list(names.values())}\n")

    for s in splits:
        img_dir = str(d[s])
        split_stats = analyze_split(img_dir, names)
        stats[s] = {
            "total_images": split_stats["total_images"],
            "empty_images": split_stats["empty_images"],
            "total_boxes": split_stats["total_boxes"],
            "box_sizes": split_stats["box_sizes"],
            "class_counts": dict(split_stats["class_counts"].most_common()),
        }

        print(f"--- Split: {s.upper()} ({split_stats['total_images']} images, {split_stats['total_boxes']} annotations) ---")
        for cls_name, count in split_stats["class_counts"].most_common():
            pct = 100.0 * count / max(split_stats["total_boxes"], 1)
            print(f"  {cls_name:18s}: {count:6d} ({pct:5.1f}%)")
        print(f"  Bounding box scales: {split_stats['box_sizes']}\n")

    # Plot class balance
    fig_splits = [s for s in ["train", "val"] if s in stats and stats[s]["total_boxes"] > 0]
    if fig_splits:
        fig, axes = plt.subplots(1, len(fig_splits), figsize=(6 * len(fig_splits), 5), squeeze=False)
        for i, s in enumerate(fig_splits):
            ax = axes[0, i]
            c = stats[s]["class_counts"]
            bars = ax.bar(list(c.keys()), list(c.values()), color="#1f77b4" if s == "train" else "#ff7f0e")
            ax.set_title(f"{s.capitalize()} Set ({stats[s]['total_images']} imgs, {stats[s]['total_boxes']} boxes)")
            ax.set_ylabel("Instance Count")
            ax.tick_params(axis="x", rotation=40)
            ax.grid(axis="y", linestyle="--", alpha=0.5)

        plt.tight_layout()
        os.makedirs(os.path.dirname(a.out_fig) or ".", exist_ok=True)
        plt.savefig(a.out_fig, dpi=150)
        print(f"Saved class balance plot to: {a.out_fig}")

    # Save JSON summary
    os.makedirs(os.path.dirname(a.out_json) or ".", exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump({"dataset": a.data, "classes": names, "splits": stats}, f, indent=2)
    print(f"Saved summary JSON to: {a.out_json}")

    # Save Markdown summary
    os.makedirs(os.path.dirname(a.out_md) or ".", exist_ok=True)
    with open(a.out_md, "w") as f:
        f.write(f"# Dataset Summary: {a.data}\n\n")
        f.write(f"**Total Classes:** {len(names)}: `{list(names.values())}`\n\n")
        f.write("![Class Balance](class_balance.png)\n\n")
        f.write("## Split Statistics\n\n")
        f.write("| Split | Images | Annotations | Small (<32px) | Medium | Large (>96px) |\n")
        f.write("|---|---|---|---|---|---|\n")
        for s, info in stats.items():
            bs = info["box_sizes"]
            f.write(f"| {s} | {info['total_images']} | {info['total_boxes']} | {bs.get('small',0)} | {bs.get('medium',0)} | {bs.get('large',0)} |\n")
        f.write("\n## Class Breakdown\n\n")
        for s, info in stats.items():
            f.write(f"### {s.capitalize()} Distribution\n\n")
            f.write("| Class | Count | Percentage |\n|---|---|---|\n")
            tot = max(info["total_boxes"], 1)
            for cls_name, cnt in info["class_counts"].items():
                f.write(f"| {cls_name} | {cnt} | {100.0 * cnt / tot:.2f}% |\n")
            f.write("\n")
    print(f"Saved Markdown report to: {a.out_md}")
