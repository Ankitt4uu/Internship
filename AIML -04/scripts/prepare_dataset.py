"""Step 1 Helper: Dataset download, verification, and preparation utility for KITTI and BDD100K."""
import argparse
import os
import sys
from pathlib import Path


def prepare_kitti():
    """Verify or download KITTI dataset in YOLO format via Ultralytics."""
    print("\n================ KITTI Dataset Preparation ================")
    print("KITTI Vision Benchmark (Object Detection 2D)")
    print("Ultralytics provides an automatic YOLO-formatted KITTI downloader.")
    print("Target splits: 7,481 training/validation images with bounding box annotations.")
    print("Classes: Car, Van, Truck, Pedestrian, Person_sitting, Cyclist, Tram, Misc\n")

    try:
        from ultralytics.data.utils import check_det_dataset
        print("Checking dataset status with Ultralytics 'kitti.yaml'...")
        dataset_info = check_det_dataset("kitti.yaml")
        print("KITTI Dataset verified successfully!")
        print(f"  Root Path: {dataset_info.get('path', 'datasets/kitti')}")
        print(f"  Train:     {dataset_info.get('train')}")
        print(f"  Val:       {dataset_info.get('val')}")
        print(f"  Classes:   {dataset_info.get('names')}")
        print("\nYou can now run:")
        print("  python scripts/explore_dataset.py --data kitti.yaml")
        print("  python scripts/train.py --data kitti.yaml --epochs 30")
    except Exception as e:
        print(f"Could not automatically download/locate KITTI: {e}")
        print("\nManual KITTI Download Instructions:")
        print("1. Download left color images of object data set (12 GB):")
        print("   https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip")
        print("2. Download training labels of object data set (5 MB):")
        print("   https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip")
        print("3. Unzip into `datasets/kitti` with subdirectories `images/train` and `labels/train`.")


def prepare_bdd100k():
    """Instructions and configuration for Berkeley DeepDrive (BDD100K)."""
    print("\n================ BDD100K Dataset Preparation ================")
    print("BDD100K: 100,000 driving videos and bounding box annotations from UC Berkeley.")
    print("Classes (10): pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign.\n")
    print("To use BDD100K:")
    print("1. Register and download BDD100K Images & 100k_det_annotations:")
    print("   Official website: https://bdd-data.berkeley.edu")
    print("   Alternative HuggingFace mirror: https://huggingface.co/datasets/bdd100k")
    print("2. Extract the dataset so the directory looks like:")
    print("   datasets/bdd100k/")
    print("     ├── images/")
    print("     │   ├── 100k/train/ (70,000 images)")
    print("     │   └── 100k/val/   (10,000 images)")
    print("     └── labels/")
    print("         ├── 100k/train/ (*.txt in YOLO format)")
    print("         └── 100k/val/   (*.txt in YOLO format)")
    print("3. Use the configuration file: data/bdd100k.yaml")
    print("4. Explore and train:")
    print("   python scripts/explore_dataset.py --data data/bdd100k.yaml")
    print("   python scripts/train.py --data data/bdd100k.yaml --epochs 30")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kitti", "bdd100k", "both"], default="kitti",
                    help="Which dataset to prepare or inspect")
    a = ap.parse_args()

    if a.dataset in ("kitti", "both"):
        prepare_kitti()
    if a.dataset in ("bdd100k", "both"):
        prepare_bdd100k()
