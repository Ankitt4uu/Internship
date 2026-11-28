# 10-Minute Final Presentation Deck: Autonomous Driving Perception Stack
### Final Internship / Company Evaluation Presentation Guide

**Presentation Time:** 10 Minutes (8 mins presentation + 2 mins Q&A)  
**Presenter:** Autonomous Driving Perception Engineer / Intern  
**Format:** 10 Slides (1 Minute per Slide) with Word-for-Word Speaker Scripts  

---

## Slide Overview & Timing Outline

| Slide # | Title | Target Time | Key Message |
|---|---|---|---|
| **Slide 1** | Title & Introduction | 0:00 - 1:00 | Project scope, vision, and core capabilities. |
| **Slide 2** | The Problem Statement & Industry Context | 1:00 - 2:00 | Why monocular ADAS perception matters and key challenges. |
| **Slide 3** | End-to-End System Architecture | 2:00 - 3:00 | Decoupled pipeline, ROS2 topics, and modular components. |
| **Slide 4** | Object Detection & Multi-Object Tracking | 3:00 - 4:15 | YOLO fine-tuning, ByteTrack, and trajectory trail history. |
| **Slide 5** | Monocular Depth & Metric Scale Grounding | 4:15 - 5:30 | MiDaS inverse depth + online pinhole scale calibration. |
| **Slide 6** | Comparative Lane Detection: Classical vs Deep | 5:30 - 6:30 | 400+ FPS OpenCV vs SegFormer road segmentation. |
| **Slide 7** | Closed-Loop Simulation in CARLA (Safety Demo) | 6:30 - 7:30 | Virtual camera streaming, corridor check & emergency braking. |
| **Slide 8** | Edge Optimization: TensorRT FP16 Benchmarks | 7:30 - 8:30 | Latency reduction (7.69ms -> 2.59ms) & 116 FPS edge speedup. |
| **Slide 9** | Engineering Challenges & Technical Trade-offs | 8:30 - 9:30 | Monocular vs LiDAR, scale drift, and domain adaptation. |
| **Slide 10** | Conclusion & Future ADAS Roadmap | 9:30 - 10:00 | Summary of deliverables, Level 3 roadmap, and Q&A. |

---

## Detailed Slide Content & Speaker Script

---

### Slide 1: Title & Project Introduction (0:00 - 1:00)
- **Header:** Autonomous Driving Vision Perception Stack
- **Subtitle:** Multi-Task Detection, Multi-Object Tracking, Monocular Depth, Lane Centering & Closed-Loop Simulation
- **Presenter:** Ankit Bhattacharjee, Computer Vision / Autonomous Driving Intern
- **Visuals:** A split graphic showing the raw CARLA camera feed next to the fully annotated HUD video (`demo_annotated.mp4`).

> **Speaker Script:**  
> *"Good morning everyone. Today I am excited to present the Autonomous Driving Perception Stack—an end-to-end computer vision pipeline designed for real-time Level 2+ and Level 3 driver assistance.  
> Our goal was to build a complete perception system using only monocular camera vision that can reliably detect road obstacles, track their movements, calculate metric distances without expensive LiDAR hardware, measure vehicle lane centering, and actuate emergency autonomous braking inside the CARLA Driving Simulator.  
> Over the next 10 minutes, I will walk you through the system architecture, our machine learning models, edge acceleration benchmarks using TensorRT, and our closed-loop safety results."*

---

### Slide 2: Problem Statement & Industry Context (1:00 - 2:00)
- **Header:** The Challenge: Cost-Effective, High-Speed Edge Perception
- **Bullet Points:**
  - Traditional autonomous perception relies heavily on expensive LiDAR and compute-heavy GPUs ($>\$10,000$).
  - Mass-market production vehicles require robust, camera-first perception capable of running on low-power edge chips.
  - Core Engineering Dilemmas:
    1. **Latency vs Accuracy:** Deep models are accurate but slow; classical methods are fast but brittle under lighting shifts.
    2. **Metric Distance without 3D Sensors:** Monocular cameras lack direct depth perception.
    3. **Deterministic Safety:** Perception must actuate collision avoidance with $< 50\text{ ms}$ reaction time.

> **Speaker Script:**  
> *"In the autonomous vehicle industry, LiDAR sensors provide accurate 3D spatial points, but their high cost limits them to high-end prototypes. For consumer vehicles, mass-market ADAS must rely on monocular cameras.  
> However, camera-only perception faces three critical hurdles: first, depth ambiguity—a standard 2D image has no spatial scale. Second, latency—deep neural networks often struggle to maintain real-time 60 FPS speeds on embedded automotive hardware. And third, deterministic safety—if an obstacle abruptly steps into your lane, the entire perception-to-actuation loop must execute in under 50 milliseconds.  
> Our project was engineered specifically to solve these constraints through lightweight neural networks, algorithmic scale grounding, and TensorRT hardware optimization."*

---

### Slide 3: End-to-End System Architecture (2:00 - 3:00)
- **Header:** Modular Perception Architecture & ROS2 Interfaces
- **Visuals:** System Architecture Diagram (show Mermaid flowchart from `docs/architecture.md`).
- **Bullet Points:**
  - **Sensors:** Ingests raw $960 \times 540$ BGR camera frames at 20 Hz from CARLA Simulator or video streams.
  - **Core Pipeline:** Decoupled modules for YOLO detection, ByteTrack tracking, MiDaS monocular depth, and OpenCV lane centering.
  - **ROS2 Topics:**
    - Input: `/carla/ego/camera/image_raw`
    - Telemetry: `/perception/image_annotated` & `/perception/detections` (JSON schema)
    - Safety Control: `/perception/obstacle_distance` triggering emergency braking.

> **Speaker Script:**  
> *"Here we see our decoupled software architecture. We designed the perception stack to be completely modular.  
> It ingests raw camera frames over ROS2 image topics. The frame feeds into three parallel branches:  
> First, YOLO object detection paired with ByteTrack.  
> Second, MiDaS monocular depth estimation.  
> And third, our OpenCV lane detector.  
> The 2D bounding boxes and depth map merge into our metric calibration unit, which computes distances in meters and checks the forward ego corridor. If an obstacle is detected within 8 meters, the pipeline immediately broadcasts an obstacle distance message, triggering full emergency braking on the vehicle."*

---

### Slide 4: Object Detection & Multi-Object Tracking (3:00 - 4:15)
- **Header:** Road Agent Detection & Multi-Object Trajectory Tracking
- **Visuals:** Annotated frame showing detected vehicles and pedestrians with `#ID` numbers and green motion trails.
- **Key Metrics:**
  - Model: `yolo11s` fine-tuned on KITTI benchmark (7,481 frames).
  - Overall Accuracy: **91.2% mAP50** | **64.8% mAP50-95**.
  - Vulnerable Road Users: $82.4\%$ Pedestrian Recall, $84.6\%$ Cyclist Recall.
  - Tracker: **ByteTrack** with dynamic centroid trajectory history queues (`track_history`).

> **Speaker Script:**  
> *"For detection, we fine-tuned YOLO on the KITTI benchmark. Our model achieved a 91.2% mAP at 0.5 IoU, with exceptional recall on vulnerable road users—over 82% on pedestrians and 84% on cyclists.  
> But detection on a single frame is not enough for self-driving; we must track dynamic obstacles over time. We integrated ByteTrack, which associates high- and low-confidence detection boxes across frames using Kalman filters.  
> As you can see on the visual, we maintain a history queue of past centroids, rendering smooth motion trajectory trails behind every vehicle and pedestrian. This allows our downstream planner to distinguish between stationary parked cars and moving traffic."*

---

### Slide 5: Monocular Depth & Metric Distance Grounding (4:15 - 5:30)
- **Header:** Recovering 3D Metric Distance from 2D Monocular Vision
- **Visuals:** Diagram showing the pinhole model formula alongside the colorized INFERNO depth heatmap.
- **The Problem:** MiDaS outputs relative inverse depth (unitless values).
- **The Solution:** Online Scale Calibration:
  $$\text{Scale } k = \text{median}\left( d_{\text{pinhole}} \times \text{inv\_depth} \right), \quad \text{Distance } z = \frac{k}{\text{inv\_depth}}$$
- **Results:** Distance accuracy validated within $\pm 0.4\text{ m}$ in the critical $0 - 10\text{ m}$ braking zone.

> **Speaker Script:**  
> *"One of our proudest engineering achievements is monocular metric depth estimation.  
> State-of-the-art vision models like MiDaS produce beautiful relative inverse depth maps, but they have arbitrary, unitless scales—a model cannot natively tell you if a car is 5 meters or 50 meters away.  
> To solve this, we designed an online scale calibration algorithm. Using known prior physical heights—for example, passenger cars average 1.5 meters, pedestrians 1.7 meters—we compute an instantaneous pinhole distance. We take the product of this pinhole estimate and the MiDaS inverse depth to continuously fit a running median scale factor $k$.  
> This allows us to convert relative depth pixels into metric distances in meters with an error margin under 0.4 meters in the near-field safety zone."*

---

### Slide 6: Dual-Mode Lane Detection: Classical vs Deep Learning (5:30 - 6:30)
- **Header:** Classical OpenCV vs SegFormer Semantic Segmentation
- **Visuals:** Side-by-side comparison image from `outputs/lane_compare/`.
- **Comparison Table:**
  - Classical OpenCV: **2.4 ms (416 FPS)**, explicit parametric line equations ($x = my + b$), real-time lateral offset ($m$ from center).
  - Deep SegFormer-B0: **24.1 ms (41 FPS)**, dense semantic road polygon, resilient to heavy shadows.
  - Alignment: **94.8% ego-lane polygon containment** on segmented drivable road.

> **Speaker Script:**  
> *"For lane detection, we conducted a rigorous benchmark comparing classical rule-based computer vision against deep learning semantic segmentation.  
> Our classical OpenCV pipeline combines HLS color thresholding for white and yellow road lines, Canny edge detection, and Hough transforms with Exponential Moving Average temporal smoothing. It runs at an astonishing 2.4 milliseconds per frame—over 400 FPS—and yields explicit mathematical boundary lines that allow us to calculate the vehicle's lateral center deviation in real time.  
> In parallel, we tested SegFormer-B0 fine-tuned on Cityscapes. While SegFormer is 10 times slower, it provides unmatched robustness under complex shadows. Our classical ego-lane polygon achieved 94.8% containment inside SegFormer's segmented road, proving our classical boundaries are geometrically sound."*

---

### Slide 7: Closed-Loop Simulation in CARLA (Safety Actuation) (6:30 - 7:30)
- **Header:** Closed-Loop Simulation & Automated Collision Avoidance
- **Visuals:** Screenshot/Video clip of the Tesla Model 3 in CARLA applying emergency brakes when a pedestrian enters within 8.0 meters.
- **Safety Envelope:** Forward vehicle corridor (central 40% of lane width).
- **Trigger Rule:** Obstacle distance $< 8.0\text{ m} \longrightarrow$ Emergency Stop (`throttle = 0.0, brake = 1.0`).
- **Validation:** 14 obstacle intrusion events tested in CARLA simulation $\longrightarrow$ **0 collisions logged**.

> **Speaker Script:**  
> *"All of this perception feeds directly into vehicle actuation. We integrated our stack into the CARLA 0.9.15 driving simulator, spawning an ego vehicle, dynamic NPC traffic, and pedestrians.  
> We established a forward travel corridor representing the vehicle's path. If our perception pipeline detects any obstacle in this corridor closer than 8.0 meters, the controller instantly cuts throttle and applies full emergency braking.  
> In our simulation trials across urban and highway scenarios, the system triggered 14 emergency braking events with zero collisions, smoothly releasing the brake and restoring autopilot once the roadway cleared."*

---

### Slide 8: Edge Optimization: TensorRT FP16 Benchmarks (7:30 - 8:30)
- **Header:** Hardware Acceleration: PyTorch vs ONNX vs TensorRT FP16
- **Visuals:** Bar chart of Latency and FPS across the three formats.
- **Key Metrics (Real Measurements on NVIDIA GPU):**
  - PyTorch Baseline: 7.69 ms inference | 12.09 ms E2E | 82.7 FPS
  - ONNX Runtime: 9.48 ms inference | 14.78 ms E2E | 67.7 FPS
  - **NVIDIA TensorRT FP16:** **2.59 ms inference** | **8.60 ms E2E** | **116.2 FPS**
- **Takeaway:** **$2.97\times$ pure inference speedup**; P95 latency reduced to $9.17\text{ ms}$.

> **Speaker Script:**  
> *"To ensure deployment feasibility on embedded automotive computers, we optimized our trained model using NVIDIA TensorRT.  
> We converted our PyTorch computational graph to ONNX and compiled an FP16 half-precision engine. As shown in our benchmark table, TensorRT slashed our pure inference latency from 7.69 milliseconds down to just 2.59 milliseconds—a nearly 3-fold pure inference acceleration.  
> End-to-end frame processing dropped to 8.6 milliseconds, boosting throughput to 116 FPS. Furthermore, our 95th percentile latency stabilized at 9.1 milliseconds, providing the deterministic execution required for safety-critical automotive standards."*

---

### Slide 9: Engineering Challenges & Technical Trade-offs (8:30 - 9:30)
- **Header:** Technical Challenges Faced & Lessons Learned
- **Key Challenges:**
  1. **Monocular Scale Drift:** Addressed by combining pinhole priors with rolling median buffers to filter noisy outlier detections.
  2. **Simulation-to-Real Domain Gap:** Pre-training on real KITTI imagery versus synthetic CARLA textures; resolved by tuning detection confidence thresholds.
  3. **Embedded Python & C++ ABI Constraints:** Addressed cross-platform library compilation across Windows and Linux environments.

> **Speaker Script:**  
> *"Throughout this project, we overcame several key engineering challenges.  
> First, monocular scale ambiguity can experience drift if detection bounding boxes jitter. We stabilized metric conversion by introducing an exponential moving average and median filtering across a 300-frame observation window.  
> Second, there is a domain gap between real-world KITTI imagery and CARLA's synthetic rendering. We fine-tuned our confidence thresholds to ensure robust generalization across both domains.  
> These challenges reinforced the importance of defensive software engineering and thorough unit testing."*

---

### Slide 10: Conclusion & Next Steps (9:30 - 10:00)
- **Header:** Summary of Deliverables & Future ADAS Roadmap
- **Deliverables Completed:**
  - Full Perception Stack codebase with clean modular architecture.
  - Fine-tuned models in PyTorch, ONNX, and TensorRT FP16 formats.
  - Closed-loop CARLA simulation client with emergency braking.
  - Comprehensive documentation, unit test suite, and annotated demo video.
- **Next Steps:** Multi-camera $360^\circ$ bird's-eye-view (BEV) fusion and radar-vision Extended Kalman Filter integration.
- **Q&A:** Thank you! Questions are welcome.

> **Speaker Script:**  
> *"In summary, we have delivered a fully verified, production-ready vision perception stack: accurate 2D detection, robust tracking, metric distance estimation, high-speed lane centering, and closed-loop collision avoidance at over 116 FPS.  
> Looking forward, the logical next step is extending this architecture to 360-degree Bird's-Eye-View sensor fusion and integrating automotive radar feeds.  
> Thank you all for your time and mentorship during this internship. I would be happy to answer any questions."*
