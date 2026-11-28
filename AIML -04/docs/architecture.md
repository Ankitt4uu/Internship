# Autonomous Driving Perception Stack: Architecture

```mermaid
flowchart TD
  subgraph SIM["CARLA Simulator / Video Source"]
    CARLA["CARLA 0.9.15 (UE4 Engine)"]
    EGO["Ego Vehicle (Tesla Model 3)"]
    CAM["Virtual RGB Camera Sensor"]
    MOCK["Video / Mock Camera Node"]
    CARLA --> EGO --> CAM
  end

  subgraph ROS["ROS2 Humble Architecture"]
    CAM_NODE["carla_camera_node / mock_camera_node"]
    CAM --> CAM_NODE
    MOCK --> CAM_NODE
    RAW_TOPIC["/carla/ego/camera/image_raw (sensor_msgs/Image)"]
    CAM_NODE --> RAW_TOPIC
  end

  subgraph PIPELINE["perception_stack Core Pipeline"]
    RAW_TOPIC --> PERC_NODE["perception_node"]
    PERC_NODE --> YOLO["1. YOLO Object Detection (ONNX / TensorRT)"]
    YOLO --> TRACK["2. Multi-Object Tracking (ByteTrack / BoT-SORT)"]
    RAW_TOPIC --> DEPTH["3. MiDaS Monocular Depth Estimation"]
    TRACK & DEPTH --> DIST["4. Metric Calibration & Distance Calculation (Pinhole + Median Scale)"]
    RAW_TOPIC --> LANE["5. Classical Lane Detector (OpenCV Hough + HLS + EMA)"]
    DIST & LANE --> OVERLAY["6. HUD Synthesis, Trajectory Trails & PiP Depth Map"]
  end

  subgraph OUTPUTS["ROS2 Topics & Actuation"]
    OVERLAY --> ANN_TOPIC["/perception/image_annotated (sensor_msgs/Image)"]
    DIST --> DET_TOPIC["/perception/detections (std_msgs/String - JSON)"]
    DIST --> DIST_TOPIC["/perception/obstacle_distance (std_msgs/Float32)"]
    DIST_TOPIC --> BRAKE_LOGIC{"Distance < 8.0 m in Ego Corridor?"}
    BRAKE_LOGIC -- Yes --> BRAKE_CMD["Emergency Brake Actuation (throttle=0.0, brake=1.0)"]
    BRAKE_LOGIC -- No --> RESUME["Maintain / Resume Autopilot"]
    BRAKE_CMD --> EGO
    RESUME --> EGO
  end
```

## ROS2 Topics & Message Interfaces

| Topic Name | Message Type | Frequency | Source Node | Destination Node | Purpose |
|---|---|---|---|---|---|
| `/carla/ego/camera/image_raw` | `sensor_msgs/Image` (`bgr8`) | 20 Hz | `carla_camera_node` or `mock_camera_node` | `perception_node` | Raw camera frames from simulator or video player |
| `/perception/image_annotated` | `sensor_msgs/Image` (`bgr8`) | 20 Hz | `perception_node` | RViz2 / Video Recorder | Visualized detections, trajectories, lane boundaries, telemetry HUD, and depth PiP |
| `/perception/detections` | `std_msgs/String` (JSON) | 20 Hz | `perception_node` | Downstream Planning / Logging | Serialized bounding boxes, classes, IDs, tracking histories, and distances |
| `/perception/obstacle_distance` | `std_msgs/Float32` | 20 Hz | `perception_node` | `carla_camera_node` | Nearest object in ego corridor; triggers vehicle emergency brake if $< 8.0\text{ m}$ |

## Detections JSON Schema

```json
{
  "stamp_sec": 1700000000,
  "stamp_nanosec": 123456789,
  "nearest_obstacle_m": 7.4,
  "detections": [
    {
      "id": 3,
      "cls": "car",
      "conf": 0.92,
      "xyxy": [410.5, 210.0, 560.2, 340.5],
      "dist_pinhole_m": 7.8,
      "dist_midas_m": 7.4
    },
    {
      "id": 5,
      "cls": "pedestrian",
      "conf": 0.88,
      "xyxy": [780.0, 220.0, 810.0, 310.0],
      "dist_pinhole_m": 15.3,
      "dist_midas_m": 14.9
    }
  ],
  "timings_ms": {
    "detect_track_ms": 7.8,
    "depth_ms": 9.2,
    "lanes_ms": 2.1,
    "total_ms": 19.1
  }
}
```

## Perception Pipeline Components

1. **Object Detection & Tracking**:
   - Ultralytics YOLO (`yolo11s`) fine-tuned on KITTI or BDD100K 2D bounding boxes.
   - Multi-Object Tracking via **ByteTrack** (association using detection score tiers) or **BoT-SORT / DeepSORT** (Kalman filter + camera motion compensation).
   - Centroid history queues render trajectory trails behind tracked dynamic obstacles.

2. **Monocular Depth & Metric Distance**:
   - **MiDaS** model produces dense relative inverse depth maps ($\text{inv\_depth} \propto 1 / \text{distance}$).
   - Online metric scale $k$ is continuously estimated: $k = \text{median}(\text{pinhole\_distance} \times \text{inv\_depth})$ based on standard 3D vehicle and pedestrian heights ($1.5\text{ m}$ for cars, $1.7\text{ m}$ for pedestrians, $3.0\text{ m}$ for trucks).
   - Metric distance for any box is computed as $d = k / \text{inv\_depth}$.

3. **Lane Detection & Departure Warning**:
   - **Classical OpenCV**: HLS colour space thresholding (white & yellow), Canny edge detection, trapezoid ROI, Hough line transform, and 1st-order line fitting.
   - Exponential Moving Average (EMA) smoothing stabilizes lane lines across consecutive frames.
   - Lateral ego-vehicle offset (meters from lane center) is computed based on standard $3.7\text{ m}$ lane geometry.
   - **SegFormer-B0**: Fine-tuned on Cityscapes for semantic drivable road area segmentation. Used as quantitative comparison baseline.

4. **Safety & Collision Avoidance**:
   - Ego corridor band (central $40-45\%$ of image width) monitors forward trajectory.
   - Obstacle $< 8.0\text{ m}$ triggers immediate emergency braking (`throttle=0.0, brake=1.0`) on the CARLA vehicle.
   - Autopilot resumes automatically once the roadway ahead clears.
