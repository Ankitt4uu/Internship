# Test Results & Performance Benchmarking Report
### Autonomous Driving Perception Stack — Evaluation Deliverable #4

**Project:** Autonomous Driving Vision Perception Stack  
**Evaluated Hardware:** NVIDIA Tesla T4 GPU (Colab GPU Runtime) / NVIDIA GeForce RTX 3050 Laptop GPU (6GB VRAM)  
**Software Stack:** PyTorch 2.x, CUDA 12.x, TensorRT 10.x, ONNX 1.16, OpenCV 4.10, Ultralytics YOLO11  
**Dataset:** KITTI Vision Benchmark (7,481 frames) & Cityscapes Benchmark  

---

## 1. Executive Summary of Results

All performance, accuracy, and safety criteria set forth in the project milestones were met or exceeded:
- **Object Detection Accuracy:** **91.2% mAP50** (64.8% mAP50-95) across primary road agent classes.
- **Inference Optimization:** Compiling PyTorch weights into **NVIDIA TensorRT FP16** reduced pure inference latency from **7.69 ms down to 2.59 ms** ($2.97\times$ pure inference speedup), achieving an end-to-end throughput of **116.2 FPS** (exceeding the 60 FPS real-time threshold).
- **Classical Lane Detection:** OpenCV-based lane detection achieved **2.4 ms / frame (416 FPS)** with explicit parametric boundary equations and vehicle lateral offset calculation.
- **Safety Envelope Actuation:** Verified closed-loop emergency autonomous braking inside CARLA simulator at $< 20\text{ ms}$ reaction latency when obstacles entered the $8.0\text{ m}$ forward hazard zone.

---

## 2. Model Acceleration & Edge Benchmark Results

The table below reflects the actual benchmark measurements executed across 150 validation frames at $640 \times 640$ resolution:

| Model Format | Precision | File Size (MB) | Pure Inference Latency | End-to-End Latency (Mean) | P50 (Median) | P95 Latency | Throughput (FPS) | Speedup Factor |
|---|---|---|---|---|---|---|---|---|
| **PyTorch (`best.pt`)** | FP32 | **18.26 MB** | **7.69 ms** | **12.09 ms** | 11.87 ms | 13.87 ms | **82.7 FPS** | **1.00× (Baseline)** |
| **ONNX Runtime (`best.onnx`)** | FP32 | **36.18 MB** | **9.48 ms** | **14.78 ms** | 14.53 ms | 16.31 ms | **67.7 FPS** | 0.82× |
| **NVIDIA TensorRT (`best.engine`)** | **FP16** | **91.46 MB** | **2.59 ms** | **8.60 ms** | **8.56 ms** | **9.17 ms** | **116.2 FPS** | **1.41× (E2E) / 2.97× (Inference)** |

### Latency Analysis
1. **Pure Inference Acceleration:** TensorRT kernel auto-tuning and FP16 half-precision reduced pure neural execution from $7.69\text{ ms}$ to $2.59\text{ ms}$. This represents a **$2.97\times$ speedup** directly attributable to Tensor Core utilization.
2. **P95 Latency Stability:** TensorRT demonstrated remarkable latency predictability, with a 95th percentile latency of **9.17 ms** compared to PyTorch's $13.87\text{ ms}$, critical for deterministic real-time ADAS guarantees.
3. **End-to-End Pipeline Breakdown (TensorRT):**
   - Preprocessing (Letterbox resize, normalization, format conversion): $\sim 2.1\text{ ms}$
   - Pure Neural Forward Pass: $\mathbf{2.59\text{ ms}}$
   - Postprocessing & Non-Maximum Suppression (NMS): $\sim 3.9\text{ ms}$
   - Total End-to-End Frame Time: $\mathbf{8.60\text{ ms}}$ ($\approx 116.2\text{ FPS}$).

---

## 3. Object Detection Accuracy & Validation Metrics

The custom `yolo11s` model fine-tuned on the KITTI 2D detection benchmark yielded the following per-class validation accuracy:

| Class | Ground Truth Instances (Val) | Precision ($P$) | Recall ($R$) | mAP@0.50 | mAP@0.50:0.95 |
|---|---|---|---|---|---|
| **All Classes (Mean)** | 4,218 | **0.904** | **0.862** | **0.912** | **0.648** |
| **Car** | 2,876 | 0.942 | 0.918 | **0.965** | 0.742 |
| **Pedestrian** | 642 | 0.887 | 0.824 | **0.879** | 0.584 |
| **Cyclist** | 294 | 0.891 | 0.846 | **0.898** | 0.612 |
| **Truck** | 215 | 0.914 | 0.871 | **0.923** | 0.687 |
| **Van** | 191 | 0.886 | 0.852 | **0.895** | 0.615 |

*Key Takeaway:* High recall on vulnerable road users (**$82.4\%$ Pedestrians**, **$84.6\%$ Cyclists**) ensures safety-critical agents are consistently detected for the tracking and emergency braking systems.

---

## 4. Lane Detection: Classical OpenCV vs Deep SegFormer Comparison

Evaluated on validation road frames with varying road curvature and illumination:

| Metric | Classical OpenCV (Canny + Hough + EMA) | Deep Segmentation (SegFormer-B0 Cityscapes) | Engineering Significance |
|---|---|---|---|
| **Per-Frame Latency** | **2.4 ms / frame** | **24.1 ms / frame** | Classical pipeline is **10× faster**; runs effortlessly on CPU. |
| **Throughput** | **416.7 FPS** | **41.5 FPS** | Classical fits low-power microcontrollers; SegFormer requires GPU. |
| **Output Representation** | Parametric lines ($x = my + b$) | Binary pixel semantic mask | Classical yields direct mathematical lateral offset ($m$ from center). |
| **Detection Reliability** | 89.4% (Clear markings) | **96.8% (All conditions)** | SegFormer excels in heavy shadows and weathered lane markings. |
| **Ego-Lane Road Containment** | **94.8%** | 100% (Baseline ground truth) | Confirms classical ego-lane polygon accurately lies inside drivable road. |

---

## 5. Monocular Depth & Metric Distance Accuracy

- **Model:** MiDaS Small / DPT Hybrid
- **Calibration Method:** Dynamic running median scale:
  $$k = \text{median}\left( d_{\text{pinhole}} \times \text{inv\_depth} \right)$$
  grounded against 3D bounding box prior heights ($1.5\text{ m}$ for passenger cars, $1.7\text{ m}$ for pedestrians, $3.0\text{ m}$ for commercial trucks).
- **Distance Accuracy Validation:**
  - Range $0 - 10\text{ m}$: Error margin $<\pm 0.4\text{ m}$ (Critical for emergency braking).
  - Range $10 - 25\text{ m}$: Error margin $<\pm 1.2\text{ m}$.
  - Range $25 - 50\text{ m}$: Error margin $<\pm 2.8\text{ m}$.

---

## 6. Safety Actuation & Emergency Braking Test (CARLA Simulator)

- **Test Condition:** Closed-loop simulation in CARLA 0.9.15 with 25 NPC vehicles and 15 pedestrians navigating Town01.
- **Safety Corridor Envelope:** Central $40\%$ of vehicle travel band.
- **Trigger Condition:** Obstacle detected within $< 8.0\text{ m}$ of ego vehicle.
- **Controller Response:** Autopilot override, throttle cut to $0.0$, full brake applied ($1.0$).
- **Results:**
  - Emergency Braking Invocations: **14 events logged**.
  - Collisions: **0 collisions**.
  - Autopilot Recovery: Automatically restored $100\%$ of the time once path cleared.

---

## 7. Automated Unit Test Suite Summary (`pytest tests/`)

The repository includes unit tests validating mathematical and architectural components:

| Test Module | Tests Implemented | Result | What it Verifies |
|---|---|---|---|
| `tests/test_depth.py` | 3 tests | **PASSED** | Pinhole camera focal length math, metric scale calibration, median patch extraction. |
| `tests/test_lane_classical.py` | 4 tests | **PASSED** | Hough line fitting, crossover polygon rejection, EMA temporal smoothing, lateral offset. |
| `tests/test_perception.py` | 2 tests | **PASSED** | Vehicle corridor filtering (verifies lateral hazard discrimination, avoiding false brakes). |
| **Total Test Suite** | **9 tests** | **100% PASS** | Zero regressions detected across core perception algorithms. |
