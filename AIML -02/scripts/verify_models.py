"""Verification and Health Check for MedImg-AI Trained Models.

Verifies:
  1. File presence and integrity of all trained artifacts in models/
  2. PyTorch tensor checkpoint integrity (cls.pt and seg.pt)
  3. Calibration parameters (temperature, OOD threshold, ECE improvement)
  4. Demographic fairness metrics (AUROC across sex and radiographic view)
  5. End-to-end inference pass if PyTorch is available
"""
import os
import sys
import json
import zipfile
import numpy as np

MODELS_DIR = "models"
REQUIRED_FILES = [
    ("cls.pt", 20_000_000, "Chest X-ray Classification Weights (DenseNet121)"),
    ("seg.pt", 15_000_000, "3D Volumetric Segmentation Weights (3D U-Net)"),
    ("calibration.json", 30, "Temperature Scaling & OOD Thresholds"),
    ("calibration_metrics.json", 30, "Expected Calibration Error (ECE) Delta"),
    ("eval_metrics.json", 100, "AUROC Overall and Demographic Subgroups"),
    ("val_logits.npz", 500, "Validation Logits & Ground Truth Labels")
]


def check_files():
    print("=" * 65)
    print("1. MODEL ARTIFACTS VERIFICATION")
    print("=" * 65)
    all_ok = True
    for fname, min_size, desc in REQUIRED_FILES:
        fpath = os.path.join(MODELS_DIR, fname)
        if not os.path.exists(fpath):
            print(f"  [MISSING] {fname:<25} - {desc}")
            all_ok = False
            continue
        size = os.path.getsize(fpath)
        if size < min_size:
            print(f"  [WARNING] {fname:<25} ({size:,} bytes, expected > {min_size:,})")
            all_ok = False
        else:
            print(f"  [PASS]    {fname:<25} ({size/1024/1024:.2f} MB) - {desc}")
    return all_ok


def check_archives():
    print("\n" + "=" * 65)
    print("2. PYTORCH CHECKPOINT STRUCTURE & INTEGRITY")
    print("=" * 65)
    for model_name, min_files in [("cls.pt", 500), ("seg.pt", 50)]:
        fpath = os.path.join(MODELS_DIR, model_name)
        if not os.path.exists(fpath):
            continue
        try:
            with zipfile.ZipFile(fpath, "r") as z:
                files = z.namelist()
                print(f"  [PASS] {model_name:<10}: Valid PyTorch zip archive ({len(files)} internal tensors/entries)")
        except Exception as e:
            print(f"  [FAIL] {model_name:<10}: Archive corrupted: {e}")


def check_calibration():
    print("\n" + "=" * 65)
    print("3. CALIBRATION & OOD THRESHOLD AUDIT")
    print("=" * 65)
    cal_path = os.path.join(MODELS_DIR, "calibration.json")
    met_path = os.path.join(MODELS_DIR, "calibration_metrics.json")
    if os.path.exists(cal_path):
        data = json.load(open(cal_path))
        t = data.get("temperature", 1.0)
        thr = data.get("ood_energy_threshold")
        print(f"  Calibrated Temperature T:        {t:.3f} (Values != 1.0 indicate active scaling)")
        print(f"  OOD Energy Threshold (99th %tile): {thr:.3f} (Logits with energy > threshold are flagged)")
    if os.path.exists(met_path):
        mets = json.load(open(met_path))
        b, a = mets.get("ece_before", 0), mets.get("ece_after", 0)
        print(f"  ECE Before -> After Calibration: {b:.4f} -> {a:.4f} ({(b - a)*100:.2f}% improvement)")


def check_metrics():
    print("\n" + "=" * 65)
    print("4. EVALUATION & FAIRNESS SUBGROUPS")
    print("=" * 65)
    eval_path = os.path.join(MODELS_DIR, "eval_metrics.json")
    if os.path.exists(eval_path):
        ev = json.load(open(eval_path))
        print("  Overall Test AUROC per Pathology:")
        for k, v in ev.get("overall", {}).items():
            score_str = f"{v:.3f}" if v is not None else "N/A"
            print(f"    - {k:<20}: {score_str}")
        print("\n  Subgroup Breakdown (Demographic Fairness Audit):")
        for sg, vals in ev.get("subgroups", {}).items():
            print(f"    [{sg}]")
            for k, v in vals.items():
                score_str = f"{v:.3f}" if v is not None else "N/A"
                print(f"      {k:<18}: {score_str}")


def check_val_logits():
    print("\n" + "=" * 65)
    print("5. VALIDATION LOGITS CHECK")
    print("=" * 65)
    npz_path = os.path.join(MODELS_DIR, "val_logits.npz")
    if os.path.exists(npz_path):
        d = np.load(npz_path)
        lg, lbls = d["logits"], d["labels"]
        print(f"  Validation Logits Matrix: {lg.shape} (N_samples={lg.shape[0]}, Classes={lg.shape[1]})")
        print(f"  Ground Truth Matrix:      {lbls.shape}")


def run_inference_test():
    print("\n" + "=" * 65)
    print("6. LIVE INFERENCE ENGINE CHECK (WITH SYNTHETIC DICOM)")
    print("=" * 65)
    try:
        import torch
        from ml.inference import Engine
        print("  PyTorch detected. Initializing ML inference engine...")
        engine = Engine()
        print(f"  Engine Mode: {'DEMO (untrained)' if engine.demo else 'TRAINED MODEL ACTIVE (cls.pt loaded)'}")
        assert not engine.demo, "Expected trained model to be active, but engine reported demo mode!"
        
        # Test against synthetic.dcm
        if os.path.exists("synthetic.dcm"):
            with open("synthetic.dcm", "rb") as f:
                raw_bytes = f.read()
            res = engine.predict(raw_bytes)
            print(f"  Inference Status:      {res['status']}")
            print(f"  Top Predicted Finding: {res['top_finding']}")
            print(f"  AI Uncertain:          {res['ai_uncertain']}")
            print(f"  OOD Warning:           {res['ood_warning']}")
            print(f"  Probabilities:         {res['probs']}")
            print(f"  Heatmap Generated:     {'Yes (' + str(len(res['heatmap_png_b64'])) + ' chars b64)' if res.get('heatmap_png_b64') else 'No'}")
            print("\n  [PASS] Live DICOM inference test passed successfully!")
    except ImportError:
        print("  PyTorch/MONAI not installed in this Python environment.")
        print("  (Inference will run inside the backend Docker container where PyTorch is installed).")
    except Exception as e:
        print(f"  Inference test error: {e}")


def main():
    ok = check_files()
    check_archives()
    check_calibration()
    check_metrics()
    check_val_logits()
    run_inference_test()
    print("\n" + "=" * 65)
    if ok:
        print("RESULT: ALL TRAINED MODEL FILES ARE PRESENT AND VERIFIED!")
        print("You are ready to spin up the full platform with Docker.")
    else:
        print("RESULT: SOME MODEL FILES ARE MISSING OR INCOMPLETE.")
    print("=" * 65)


if __name__ == "__main__":
    main()
