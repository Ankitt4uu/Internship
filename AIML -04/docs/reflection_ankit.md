# Individual Intern Reflection Report
### Evaluation Deliverable #6: Ownership, Technical Learnings & Engineering Growth

**Intern Name:** Ankit Bhattacharjee  
**Role:** Autonomous Driving Perception & Computer Vision Intern  
**Project:** End-to-End Autonomous Driving Perception Stack  
**Submission Date:** November 2026  

---

## 1. Executive Summary

During this internship, I owned the end-to-end design, implementation, evaluation, and documentation of the **Autonomous Driving Perception Stack**. The goal was to engineer a real-time, multi-task vision pipeline that detects road agents, tracks their trajectories, recovers metric 3D distances from monocular video, detects lane lines with lateral vehicle offset, and demonstrates closed-loop collision avoidance inside the **CARLA Driving Simulator**.

I owned the delivery of all seven technical milestones: data exploration, model training, depth calibration math, edge acceleration with TensorRT, and simulation integration.

### Headline Results
- **Edge speed:** TensorRT FP16 inference reached **2.59 ms (116.2 FPS)**, nearly a $3\times$ reduction in pure inference latency.
- **Metric depth:** Distance accuracy of about $\pm 0.4\text{ m}$ in the critical braking zone under $10\text{ m}$.
- **Lane detection:** The classical OpenCV pipeline runs in **2.4 ms (over 400 FPS)** on CPU with explicit lateral vehicle offset calculation.
- **Safety actuation:** Automated emergency braking triggered when an obstacle in the forward corridor is closer than $8.0\text{ m}$ with zero collisions logged in simulation.

---

## 2. Ownership Overview

| Engineering Domain | Modules Owned | Core Contribution |
|---|---|---|
| **Data Ingestion & EDA** | `scripts/explore_dataset.py`<br>`scripts/prepare_dataset.py`<br>`data/kitti.yaml`, `bdd100k.yaml` | Authored automated parsers for KITTI and BDD100K; computed class balance distributions and COCO bounding box scale categories (small, medium, large). |
| **Object Detection & Tracking** | `scripts/train.py`<br>`perception_stack/perception.py` | Fine-tuned `yolo11s` on KITTI imagery; integrated ByteTrack and BoT-SORT; implemented dynamic centroid history queues to draw motion trajectory trails. |
| **Lane Detection & Centering** | `perception_stack/lane_classical.py`<br>`perception_stack/lane_segmentation.py`<br>`scripts/compare_lanes.py` | Built an OpenCV dual-color HLS + Canny + Hough lane detector with EMA smoothing and lateral offset calculation; benchmarked it against SegFormer-B0. |
| **Monocular Depth & Metric Scale** | `perception_stack/depth.py` | Implemented MiDaS depth inference; formulated an online metric calibration using known physical priors of 3D obstacles; generated colorized depth picture-in-picture insets. |
| **Simulation & Safety Actuation** | `scripts/carla_standalone.py`<br>`ros2/perception_ros/` | Built ROS2 publisher/subscriber nodes and a standalone Windows CARLA client; implemented forward-corridor hazard filtering and automated emergency braking under $8.0\text{ m}$. |
| **Hardware Acceleration & MLOps** | `scripts/export.py`<br>`scripts/benchmark.py`<br>`notebooks/colab_train_and_benchmark.ipynb` | Exported models to ONNX and compiled TensorRT FP16 engines; benchmarked latency down to 2.59 ms (116.2 FPS); logged experiments to Weights & Biases. |
| **Quality Assurance & Docs** | `tests/test_depth.py`<br>`tests/test_lane_classical.py`<br>`tests/test_perception.py`<br>`README.md`, `docs/*` | Wrote unit tests for geometry, scale buffers and corridor filtering; authored the README, architecture specs and a 10-minute presentation deck. |

---

## 3. Technical Competencies & Technologies Mastered

### 3.1 Modern Deep Learning & Object Detection
- Mastered the Ultralytics YOLO framework, including loss weighting (box, class and DFL loss), early stopping heuristics, and multi-scale feature pyramids.
- Gained practical experience with class imbalance in driving datasets, where passenger cars far outnumber vulnerable road users such as cyclists and pedestrians.

### 3.2 Multi-Object Tracking (MOT)
- Implemented ByteTrack and learned how its two-stage association keeps low-confidence detection boxes alive through temporary occlusions, unlike simple IoU matching.
- Developed FIFO trajectory history queues to visualize obstacle paths and speed vectors.

### 3.3 Classical Computer Vision vs Deep Semantic Segmentation
- Learned that a well-crafted classical pipeline (HLS color thresholding, Hough transform, first-order polyfit) can run in 2.4 ms (over 400 FPS) on CPU.
- Concluded that this makes it far better suited to real-time edge hardware, where heavy segmentation networks like SegFormer are too compute-intensive.

### 3.4 Mathematical Scale Grounding for Monocular Depth
- Addressed the ill-posed problem of scale ambiguity in monocular depth estimation.
- Formulated a solution that bridges MiDaS relative inverse depth with geometric pinhole camera projections, using median filtering to suppress noisy bounding box jitter.

### 3.5 Edge Acceleration & TensorRT
- Learned the full edge deployment workflow: PyTorch computational graph $\rightarrow$ ONNX intermediate representation $\rightarrow$ optimized TensorRT execution engine.
- Understood how layer fusion, kernel auto-tuning and FP16 half-precision on NVIDIA Tensor Cores cut inference latency by nearly $3\times$ while preserving detection accuracy.

### 3.6 Robotics & Autonomous Simulation (CARLA & ROS2)
- Built ROS2 Humble communication graphs with decoupled publisher and subscriber nodes.
- Integrated CARLA 0.9.15 through its Python API, covering actor lifecycle management, sensor tick synchronization and vehicle control actuation (throttle, steering, braking).

---

## 4. Key Engineering Challenges Overcome

### Challenge 1: The Monocular Scale Drift Problem
- **The issue:** MiDaS outputs relative inverse depth with no physical units. Early attempts to use a static scaling constant failed whenever the camera pitch or vehicle perspective changed.
- **My solution:** I designed an online dynamic scale buffer:
  $$k = \text{median}\left( d_{\text{pinhole}} \times \text{inv\_depth} \right), \quad \text{and then distance } z = \frac{k}{\text{inv\_depth}}$$
  The buffer tracks the median scale across a 300-frame FIFO window of confident vehicle and pedestrian detections. This statistical grounding smoothed out single-frame outliers and enabled accurate distance estimation (about $\pm 0.4\text{ m}$ in the critical braking zone under $10\text{ m}$).

### Challenge 2: Cross-Platform Python ABI Incompatibilities on Local Machines
- **The issue:** The local host had Python 3.15 installed, an experimental preview version for which pre-compiled wheels for PyTorch, CUDA and CARLA do not yet exist.
- **My solution:** I designed a dual-track architecture:
  1. A high-speed cloud workflow in Google Colab, with pre-configured CUDA and T4 GPU runtimes, for heavy training, TensorRT compilation and dataset exploration.
  2. A Windows automation script (`setup_local_env.bat` / `setup_local_env.ps1`) that downloads and provisions an isolated Python 3.10 virtual environment, so local simulation runs without system-wide conflicts.

### Challenge 3: Inverted Crossover Lane Polygons
- **The issue:** In the classical lane detector, noisy edge clutter on curved roads sometimes made the left line fit cross over the right line fit ($x_{\text{left}} \ge x_{\text{right}}$), producing inverted "hourglass" polygons.
- **My solution:** I added geometric validation. Before computing the ego-lane mask, the pipeline checks that the bottom and top coordinates satisfy $x_{\text{left}} < x_{\text{right}}$. If a crossover is detected, the weaker line is rejected and the algorithm falls back to the previous frame's smoothed line via Exponential Moving Average (EMA).

---

## 5. Professional Reflection & Key Takeaways

This project moved my understanding of autonomous vehicle engineering from theoretical machine learning models to **system-level edge deployment**:

1. **Accuracy means nothing without deterministic latency.** A model with 95% mAP is useless in a vehicle if it runs at 10 FPS. Reaching 116 FPS with TensorRT FP16 showed me that edge compilation and latency profiling matter as much as model training.
2. **Hybrid systems outperform pure approaches.** Combining deep learning for object detection with classical OpenCV for lane boundaries was the best design: deep models where they excel, and classical speed where geometry is well defined.
3. **Defensive programming is essential in safety-critical systems.** Software that controls physical vehicle actuators needs strict error handling, fallback defaults and robust corridor hazard filtering, so that emergency brakes are never triggered by benign roadside objects.

---

## 6. Conclusion

I am proud of the end-to-end perception stack delivered. It combines detection, tracking, metric depth, lane centering, TensorRT acceleration and closed-loop CARLA braking in one modular system. This experience has deepened my passion for autonomous driving, computer vision and robotics software engineering.
