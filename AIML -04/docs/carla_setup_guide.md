# CARLA Simulator & ROS2 Integration Guide

This guide covers installing and running CARLA Simulator (0.9.15), streaming camera frames to the perception stack, and actuating emergency braking on obstacles.

---

## 1. System Requirements & Recommendations

- **OS**: Windows 10/11 or Ubuntu 22.04 LTS (Native or WSL2)
- **GPU**: NVIDIA GPU with >= 4 GB VRAM (RTX 3050 Laptop / RTX 3060 or higher)
- **CARLA Version**: **0.9.15** (Recommended for compatibility with Python 3.10 and ROS2 Humble)

---

## 2. Option A: Windows Native Setup (Fastest & Simplest, No ROS2 Required)

If you are on Windows and want to run CARLA directly with Python:

### Step 1: Download & Extract CARLA 0.9.15 for Windows
1. Download the CARLA Windows precompiled package:
   - [CARLA_0.9.15.zip (GitHub Release)](https://github.com/carla-simulator/carla/releases/tag/0.9.15)
2. Extract the zip file (e.g. to `C:\CARLA_0.9.15`).

### Step 2: Install Python Client
In your Python environment (Python 3.8 - 3.10 recommended):
```bash
pip install carla==0.9.15
```

### Step 3: Launch CARLA Server
In PowerShell:
```powershell
cd C:\CARLA_0.9.15
.\CarlaUE4.exe -quality-level=Low -benchmark -fps=20
```
> **Tip for RTX 3050 (6GB VRAM):** `-quality-level=Low` ensures smooth 30-60 FPS without exhausting GPU VRAM.

### Step 4: Run the Standalone Perception Stack
In this repository:
```bash
python scripts/carla_standalone.py --weights best.pt --num-vehicles 20 --num-walkers 15 --brake-distance 8.0
```
This spawns the ego vehicle, attaches the camera, runs detection, tracking, depth, and lanes, and applies emergency braking when obstacles are detected within 8 meters!

---

## 3. Option B: Linux / WSL2 with ROS2 Humble

For full ROS2 node integration:

### Step 1: Install ROS2 Humble (Ubuntu 22.04)
```bash
sudo apt update && sudo apt install -y locales
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8

# Setup ROS2 repository
sudo apt install -y software-properties-common curl
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu jammy main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

sudo apt update
sudo apt install -y ros-humble-desktop python3-colcon-common-extensions ros-humble-cv-bridge
source /opt/ros/humble/setup.bash
```

### Step 2: Install CARLA 0.9.15 on Linux
```bash
# Download and extract CARLA Linux package
wget https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_0.9.15.tar.gz
mkdir -p ~/carla && tar -xzf CARLA_0.9.15.tar.gz -C ~/carla

# Launch CARLA server
cd ~/carla && ./CarlaUE4.sh -quality-level=Low
```

### Step 3: Build the ROS2 Package
```bash
# In the repository root
pip install -e .
pip install carla==0.9.15

# Build perception_ros
cd ros2
colcon build --packages-select perception_ros
source install/setup.bash
```

### Step 4: Launch Perception Nodes
```bash
ros2 launch perception_ros perception.launch.py weights:=/path/to/best.pt carla_host:=localhost
```
The node subscribes to the camera stream, detects obstacles, publishes telemetry to `/perception/*` topics, triggers the emergency brake on `/perception/obstacle_distance`, and writes the drive demo to `outputs/carla_demo.mp4`.

---

## 4. Option C: ROS2 Mock Pipeline (No CARLA Server Needed)

To test and verify the ROS2 nodes without running the heavy CARLA UE4 simulator:
```bash
# In the ros2 folder:
source install/setup.bash
ros2 launch perception_ros perception_mock.launch.py weights:=best.pt source:=data/sample_drive.mp4
```
The mock camera node streams the video over `/carla/ego/camera/image_raw`, while the perception node processes frames and logs obstacle reactions.
