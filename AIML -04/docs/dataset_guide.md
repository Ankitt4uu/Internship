# Autonomous Driving Perception: Dataset Guide & Instructions

This document explains what datasets are supported, which one you need to download, how to download them, and how to verify and explore them.

---

## 1. Quick Recommendation: Which Dataset Should You Use?

| Dataset | Best For | Size | Download Method | Recommendation |
|---|---|---|---|---|
| **KITTI Vision Benchmark** | 2D Object Detection, 3D Bounding Boxes, Fast Prototyping | ~12 GB (images + labels) | **Automatic via Ultralytics** (Zero manual download!) | **Recommended for starting immediately** |
| **BDD100K (UC Berkeley)** | Diverse Weather, Night Driving, 10 Classes, Crowded Urban Roads | ~10 GB (100k images subset) | Manual registration at [bdd-data.berkeley.edu](https://bdd-data.berkeley.edu) | Recommended for production/advanced experiments |
| **Cityscapes** | Drivable Area Semantic Road Segmentation | Pre-trained weights (HuggingFace) | **Automatic** (`nvidia/segformer-b0-finetuned-cityscapes-512-1024`) | No dataset download required for inference/comparison! |
| **Synthetic Sample Sequence** | Instant Testing & Code Verification | ~5 MB | Generated via `scripts/generate_sample_data.py` | Immediate local test |

---

## 2. Option 1: KITTI Vision Benchmark (Recommended)

### Automatic Download (Fastest)
Ultralytics includes a built-in automated recipe for KITTI in YOLO format. When you run:
```bash
python scripts/prepare_dataset.py --dataset kitti
```
or
```bash
python scripts/explore_dataset.py --data kitti.yaml
```
Ultralytics will automatically download, unpack, and arrange KITTI in the standard YOLO structure under `../datasets/kitti`.

### Manual Download (If Automatic Fails)
1. Download **Left color images of object data set (12 GB)**:
   - URL: [https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip)
2. Download **Training labels of object data set (5 MB)**:
   - URL: [https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip)
3. Extract into `datasets/kitti/`:
   ```
   datasets/kitti/
   ├── images/
   │   ├── train/ (6,000 images, .png)
   │   └── val/   (1,481 images, .png)
   └── labels/
       ├── train/ (*.txt in YOLO format: <class> <x_center> <y_center> <width> <height>)
       └── val/   (*.txt)
   ```

### KITTI Classes (8 classes):
`0: Car, 1: Van, 2: Truck, 3: Pedestrian, 4: Person_sitting, 5: Cyclist, 6: Tram, 7: Misc`

---

## 3. Option 2: BDD100K (UC Berkeley)

BDD100K is one of the largest and most diverse autonomous driving datasets, featuring 100,000 video clips captured across various weather conditions (rainy, foggy, snowy, clear) and times of day (daytime, dawn/dusk, nighttime).

### How to Download BDD100K:
1. Register and download from the official UC Berkeley DeepDrive portal:
   - Portal: [https://bdd-data.berkeley.edu](https://bdd-data.berkeley.edu)
   - Alternatively, use the HuggingFace dataset mirror: [https://huggingface.co/datasets/bdd100k](https://huggingface.co/datasets/bdd100k)
2. Download:
   - `100k Images` (or `10k Images` for a lighter experiment)
   - `100k Detection Labels (2D Bounding Boxes)`
3. Convert or extract to YOLO format under `datasets/bdd100k/`:
   ```
   datasets/bdd100k/
   ├── images/
   │   ├── 100k/train/ (70,000 images)
   │   └── 100k/val/   (10,000 images)
   └── labels/
       ├── 100k/train/ (*.txt)
       └── 100k/val/   (*.txt)
   ```
4. Configuration file is ready in `data/bdd100k.yaml`:
   ```bash
   python scripts/explore_dataset.py --data data/bdd100k.yaml
   python scripts/train.py --data data/bdd100k.yaml --epochs 30
   ```

### BDD100K Classes (10 classes):
`0: pedestrian, 1: rider, 2: car, 3: truck, 4: bus, 5: train, 6: motorcycle, 7: bicycle, 8: traffic light, 9: traffic sign`

---

## 4. Cityscapes & SegFormer (No Manual Download Needed)

For **Milestone 3** (Lane detection comparison: classical vs segmentation), our pipeline utilizes `nvidia/segformer-b0-finetuned-cityscapes-512-1024`.
- The neural network weights are automatically downloaded from HuggingFace when `RoadSegmenter()` is initialized.
- **You do NOT need to download the 50 GB Cityscapes dataset** to run the segmentation model or perform lane comparisons!

---

## 5. Instant Local Test (Zero Download Required)

To immediately test the entire perception pipeline (detection, tracking, depth, and lanes) without waiting for multi-gigabyte downloads:
```bash
# 1. Generate synthetic test driving clip
python scripts/generate_sample_data.py --out data/sample_drive.mp4 --frames 120

# 2. Run the perception pipeline
python scripts/pipeline.py --source data/sample_drive.mp4 --out outputs/demo.mp4 --show-depth-pip
```
This generates an annotated video with obstacle detection, ByteTrack tracking IDs, MiDaS depth PiP, and lane centering in seconds.
