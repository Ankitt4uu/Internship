"""Dataset Preparation Utility.

Formats CheXpert, NIH ChestX-ray14, RSNA Pneumonia, or Synthetic datasets into
standardized format for MedImg-AI training.

Standard output format: data/processed/labels.csv with columns:
  - path: Relative path to image file (under --img-root)
  - patient_id: Patient identifier (for patient-level splitting without data leakage)
  - Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion (1, 0, or -1)
  - sex: (Optional) 'M' or 'F' for fairness/bias audits
  - view: (Optional) 'PA' or 'AP' for subgroup evaluation

Usage:
    # 1. Generate synthetic dataset for immediate testing (no external downloads needed):
    python scripts/prepare_dataset.py --source synthetic --count 60

    # 2. Process CheXpert (CheXpert-v1.0-small):
    python scripts/prepare_dataset.py --source chexpert --input-csv data/raw/CheXpert-v1.0-small/train.csv

    # 3. Process NIH ChestX-ray14:
    python scripts/prepare_dataset.py --source nih --input-csv data/raw/nih/Data_Entry_2017.csv
"""
import argparse
import os
import re
import csv
import struct
import zlib
import numpy as np

LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]


def save_png(path, array_uint8):
    """Save 2D uint8 numpy array as PNG using only standard library (zlib+struct)."""
    h, w = array_uint8.shape
    raw_data = b"".join(b"\x00" + bytes(array_uint8[y, :]) for y in range(h))
    compressed = zlib.compress(raw_data)
    
    def chunk(tag, data):
        c = tag + data
        crc = struct.pack(">I", zlib.crc32(c) & 0xffffffff)
        return struct.pack(">I", len(data)) + c + crc

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) # 8-bit grayscale
    png += chunk(b"IDAT", compressed)
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def process_chexpert(input_csv, output_csv):
    rows_out = []
    with open(input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            path_val = r.get("Path") or r.get("path")
            match = re.search(r"patient(\d+)", str(path_val))
            pid = match.group(0) if match else "unknown"
            out_row = {
                "path": path_val,
                "patient_id": pid,
                "sex": r.get("Sex", "U"),
                "view": r.get("AP/PA", "PA")
            }
            for lbl in LABELS:
                val = r.get(lbl, "0")
                out_row[lbl] = float(val) if val not in ("", None) else 0.0
            rows_out.append(out_row)

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    fieldnames = ["path", "patient_id"] + LABELS + ["sex", "view"]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"Saved standardized labels to {output_csv} ({len(rows_out)} rows).")


def process_nih(input_csv, output_csv):
    rows_out = []
    with open(input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            findings = r.get("Finding Labels", "").split("|")
            out_row = {
                "path": r.get("Image Index"),
                "patient_id": str(r.get("Patient ID")),
                "sex": r.get("Patient Gender", "U"),
                "view": r.get("View Position", "PA")
            }
            for lbl in LABELS:
                nih_target = "Effusion" if lbl == "Pleural Effusion" else lbl
                out_row[lbl] = 1.0 if nih_target in findings else 0.0
            rows_out.append(out_row)

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    fieldnames = ["path", "patient_id"] + LABELS + ["sex", "view"]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"Saved standardized labels to {output_csv} ({len(rows_out)} rows).")


def generate_synthetic(raw_dir, output_csv, count=60):
    """Generates synthetic simulated chest X-rays for instant testing and CI."""
    os.makedirs(raw_dir, exist_ok=True)
    records = []
    rng = np.random.default_rng(42)

    print(f"Generating {count} synthetic chest X-ray images in {raw_dir}...")
    for i in range(count):
        patient_idx = i // 2  # 2 views or images per patient
        pid = f"synth_patient_{patient_idx:04d}"
        filename = f"synth_img_{i:04d}.png"
        filepath = os.path.join(raw_dir, filename)

        yy, xx = np.mgrid[:224, :224]
        chest = np.exp(-(((xx - 112) / 80) ** 2 + ((yy - 112) / 95) ** 2))
        left_lung = np.exp(-(((xx - 75) / 28) ** 2 + ((yy - 110) / 48) ** 2))
        right_lung = np.exp(-(((xx - 149) / 28) ** 2 + ((yy - 110) / 48) ** 2))
        heart = np.exp(-(((xx - 125) / 32) ** 2 + ((yy - 135) / 30) ** 2))

        base = chest * 0.4 + (1.0 - (left_lung + right_lung) * 0.6) * 0.3 + heart * 0.3
        noise = rng.normal(0, 0.04, (224, 224))
        img_arr = np.clip((base + noise), 0, 1)
        uint8_img = (img_arr * 255).astype(np.uint8)

        save_png(filepath, uint8_img)

        # Store path relative to data/raw if under data/raw, else bare filename
        rel_path = f"synthetic/{filename}" if "synthetic" in raw_dir else filename
        row = {
            "path": rel_path,
            "patient_id": pid,
            "sex": "M" if patient_idx % 2 == 0 else "F",
            "view": "PA" if i % 2 == 0 else "AP",
        }
        for lbl in LABELS:
            row[lbl] = float(rng.choice([0.0, 1.0], p=[0.75, 0.25]))
        records.append(row)

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    fieldnames = ["path", "patient_id"] + LABELS + ["sex", "view"]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"Generated {count} images in {raw_dir} and saved labels to {output_csv}.")



def main():
    p = argparse.ArgumentParser(description="Prepare dataset for MedImg-AI")
    p.add_argument("--source", choices=["synthetic", "chexpert", "nih"], default="synthetic")
    p.add_argument("--input-csv", help="Path to raw dataset CSV (for chexpert or nih)")
    p.add_argument("--output-csv", default="data/processed/labels.csv", help="Path for formatted CSV")
    p.add_argument("--raw-dir", default="data/raw/synthetic", help="Output directory for synthetic images")
    p.add_argument("--count", type=int, default=60, help="Number of synthetic images to generate")
    args = p.parse_args()

    if args.source == "synthetic":
        generate_synthetic(args.raw_dir, args.output_csv, args.count)
    elif args.source == "chexpert":
        if not args.input_csv:
            raise ValueError("--input-csv is required when source is chexpert")
        process_chexpert(args.input_csv, args.output_csv)
    elif args.source == "nih":
        if not args.input_csv:
            raise ValueError("--input-csv is required when source is nih")
        process_nih(args.input_csv, args.output_csv)


if __name__ == "__main__":
    main()
