# Individual Intern Reflection Report
### Evaluation Deliverable #6: Ownership, Technical Learnings & Engineering Growth

**Intern Name:** Ankit Bhattacharjee  
**Role:** Autonomous Driving Perception & Computer Vision Intern  
**Project:** End-to-End Autonomous Driving Perception Stack  
**Submission Date:** November 2026  

---

## 1. Executive Summary & Ownership Overview

During this internship, I owned the end-to-end design, implementation, evaluation, and documentation of the **Autonomous Driving Perception Stack**. The objective of this project was to engineer a real-time, multi-task vision pipeline capable of detecting road agents, tracking their trajectories, recovering metric 3D distances from monocular video, detecting lane lines with lateral vehicle offset calculation, and demonstrating closed-loop collision avoidance inside the **CARLA Driving Simulator**.

I owned the delivery of all seven technical milestones, including data exploration, model training, depth calibration math, edge acceleration using TensorRT, and simulation integration.

### Ownership Breakdown by Component

| Engineering Domain | Specific Modules Owned & Authored | Core Contribution |
|---|---|---|
| **Data Ingestion & EDA** | `scripts/explore_dataset.py`<br>`scripts/prepare_dataset.py`<br>`data/kitti.yaml`, `bdd100k.yaml` | Authored automated parsers for KITTI & BDD100K; computed class balance distributions and COCO bounding box scale categorizations ($<32^2\text{px}$, $32^2-96^2\text{px}$, $>96^2\text{px}$). |
| **Object Detection & Tracking** | `scripts/train.py`<br>`perception_stack/perception.py` | Configured and fine-tuned `yolo11s` on KITTI imagery; integrated **ByteTrack** and **BoT-SORT**; implemented dynamic centroid history queues to render motion trajectory trails. |
| **Lane Detection & Centering** | `perception_stack/lane_classical.py`<br>`perception_stack/lane_segmentation.py`<br>`scripts/compare_lanes.py` | Built an OpenCV dual-color HLS + Canny + Hough lane detector with exponential moving average (EMA) smoothing and lateral offset calculation; benchmarked against **SegFormer-B0**. |
| **Monocular Depth & Metric Scale** | `perception_stack/depth.py` | Implemented MiDaS depth inference; formulated an online metric calibration algorithm using known 3D obstacle physical priors ($d = k / \text{inv\_depth}$); generated colorized depth PiP insets. |
| **Simulation & Safety Actuation** | `scripts/carla_standalone.py`<br>`ros2/perception_ros/` | Built ROS2 publisher/subscriber nodes and a standalone Windows CARLA client; implemented forward vehicle corridor hazard filtering and automated emergency braking under $8.0\text{ m}$. |
| **Hardware Acceleration & MLOps** | `scripts/export.py`<br>`scripts/benchmark.py`<br>`notebooks/colab_train_and_benchmark.ipynb` | Exported models to ONNX and compiled **TensorRT FP16** engines; benchmarked inference latency down to **2.59 ms (116.2 FPS)**; logged experiments to Weights & Biases. |
| **Quality Assurance & Docs** | `tests/test_depth.py`<br>`tests/test_lane_classical.py`<br>`tests/test_perception.py`<br>`README.md`, `docs/*` | Authored unit tests validating geometry, scale buffers, and corridor filtering; authored enterprise README, architecture specs, and 10-minute presentation deck. |

---

## 2. Technical Competencies & Technologies Mastered

Throughout this project, I gained deep hands-on experience across multiple engineering layers:

### 1. Modern Deep Learning & Object Detection
- Mastered the Ultralytics YOLO framework, including loss function weighting (box, class, DFL loss), early stopping heuristics, and multi-scale feature pyramids.
- Gained practical experience handling class imbalance in autonomous driving datasets where passenger cars significantly outnumber vulnerable road users like cyclists and pedestrians.

### 2. Multi-Object Tracking (MOT)
- Implemented **ByteTrack**, learning the distinction between simple IoU matching and two-stage association that preserves low-confidence detection boxes across temporary occlusions.
- Developed FIFO trajectory history queues to visualize dynamic obstacle paths and speed vectors.

### 3. Classical Computer Vision vs Deep Semantic Segmentation
- Gained an appreciation for classical computer vision: realized that a well-crafted classical OpenCV pipeline (HLS color thresholding, Hough transform, 1st-order polyfit) can execute in **2.4 ms (over 400 FPS)** on CPU, making it vastly superior for real-time edge microcontrollers where heavy segmentation networks like SegFormer are too compute-intensive.

### 4. Mathematical Scale Grounding for Monocular Depth
- Addressed the fundamental ill-posed problem of monocular depth estimation (scale ambiguity).
- Formulated a mathematical solution that bridges raw relative inverse depth from MiDaS with geometric pinhole camera projections, using statistical median filtering to avoid noisy bounding box jitter.

### 5. Edge Acceleration & TensorRT
- Learned the end-to-end edge deployment workflow: PyTorch computational graph $\rightarrow$ ONNX intermediate representation $\rightarrow$ TensorRT optimized execution engine.
- Understood how layer fusion, kernel auto-tuning, and FP16 half-precision on NVIDIA Tensor Cores reduce inference latency by nearly $3\times$ while preserving detection accuracy.

### 6. Robotics & Autonomous Simulation (CARLA & ROS2)
- Built ROS2 Humble communication graphs with decoupled publisher and subscriber nodes.
- Integrated CARLA 0.9.15 via its Python API, learning actor lifecycle management, sensor tick synchronization, and vehicular control actuation (throttle, steering, braking).

---

## 3. Key Engineering Challenges Overcome

### Challenge 1: The Monocular Scale Drift Problem
- **The Issue:** MiDaS outputs relative inverse depth without physical units. Early attempts to assign a static scaling constant failed whenever the camera pitch shifted or vehicle perspective varied.
- **My Solution:** I designed an online dynamic scale buffer:
  $$k = \text{median}\left( d_{\text{pinhole}} \times \text{inv\_depth} \right)$$
  The buffer continuously tracks the median scale across a 300-frame FIFO window of confident vehicle and pedestrian detections. This statistical grounding smoothed out single-frame outliers and enabled accurate distance estimation ($\pm 0.4\text{ m}$ in the critical $<10\text{ m}$ braking zone).

### Challenge 2: Cross-Platform Python ABI Incompatibilities on Local Machines
- **The Issue:** The local host environment had Python 3.15 installed, an experimental preview version for which pre-compiled wheels for PyTorch, CUDA, and CARLA do not yet exist.
- **My Solution:** I designed a dual-track architecture:
  1. Built a high-speed cloud workflow in Google Colab with pre-configured CUDA and T4 GPU runtimes for heavy training, TensorRT compilation, and dataset exploration.
  2. Developed a Windows automation script (`setup_local_env.bat` / `setup_local_env.ps1`) that downloads and provisions an isolated Python 3.10 virtual environment, ensuring seamless local simulation without system-wide conflicts.

### Challenge 3: Inverted Crossover Lane Polygons
- **The Issue:** In the classical lane detector, noisy edge clutter on curved roads occasionally caused the left line fit to cross over the right line fit ($x_{\text{left}} \ge x_{\text{right}}$), drawing inverted "hourglass" polygons.
- **My Solution:** I added geometric validation rules: before computing the ego-lane mask, the pipeline validates that bottom and top coordinates satisfy $x_{\text{left}} < x_{\text{right}}$. If crossover is detected, the weaker line is rejected and the algorithm falls back to the previous frame's smoothed line via Exponential Moving Average (EMA).

---

## 4. Professional Reflection & Key Takeaways

This project transformed my understanding of autonomous vehicle engineering from theoretical machine learning models into **system-level edge deployment**:

1. **Accuracy Means Nothing Without Deterministic Latency:** A model with 95% mAP is useless in an autonomous vehicle if it runs at 10 FPS. Achieving 116 FPS with TensorRT FP16 showed me that edge compilation and latency profiling are just as critical as model training.
2. **Hybrid Systems Outperform Pure Approaches:** Combining deep learning for object detection with classical OpenCV for lane boundaries proved to be the optimal design—maximizing accuracy where deep models excel, while leveraging classical speed where geometry is well-defined.
3. **Defensive Programming in Safety-Critical Systems:** Writing software that controls physical vehicle actuators requires strict error handling, fallback defaults, and robust corridor hazard filtering to ensure emergency brakes are never triggered by benign roadside objects.

I am proud of the end-to-end perception stack delivered. This experience has deepened my passion for autonomous driving, computer vision, and robotics software engineering.
