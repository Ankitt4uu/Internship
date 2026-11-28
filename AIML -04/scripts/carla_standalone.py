"""Standalone CARLA Perception Runner (No ROS2 required).

Runs the full PerceptionStack directly inside CARLA Simulator on Windows or Linux:
1. Connects to CARLA server and spawns ego vehicle + front camera.
2. Spawns NPC vehicles and pedestrians.
3. Streams frames through PerceptionStack (YOLO + ByteTrack + MiDaS + Lanes).
4. Actuates CARLA vehicle controls: triggers emergency braking when obstacle < 8.0 m.
5. Displays live HUD window and records demo video to outputs/carla_demo.mp4.
"""
import argparse
import glob
import os
import queue
import random
import sys
import time
from pathlib import Path
from typing import Optional

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from perception_stack import PerceptionStack


def find_and_import_carla(carla_root: Optional[str] = None):
    """Attempt to import carla directly, or auto-discover its .whl/.egg from CARLA installation."""
    try:
        import carla
        return carla
    except ImportError:
        pass

    # Potential CARLA root directories on Windows / Linux
    search_dirs = [
        carla_root,
        "C:/CARLA_0.9.15",
        "C:/CARLA",
        "D:/CARLA_0.9.15",
        "D:/CARLA",
        "~/carla",
        os.environ.get("CARLA_ROOT"),
    ]
    valid_dirs = [Path(d).expanduser() for d in search_dirs if d and Path(d).expanduser().exists()]

    for root in valid_dirs:
        dist_dir = root / "PythonAPI" / "carla" / "dist"
        if dist_dir.exists():
            # Look for wheel or egg files
            pkgs = list(dist_dir.glob("*.whl")) + list(dist_dir.glob("*.egg"))
            # Prioritize matching python version
            py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
            for p in pkgs:
                if py_tag in p.name:
                    sys.path.insert(0, str(p))
                    try:
                        import carla
                        print(f"Loaded CARLA Python API from: {p}")
                        return carla
                    except ImportError:
                        pass
            # Fallback to any package in dist
            for p in pkgs:
                sys.path.insert(0, str(p))
                try:
                    import carla
                    print(f"Loaded CARLA Python API from: {p}")
                    return carla
                except ImportError:
                    pass

    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost", help="CARLA server host IP")
    ap.add_argument("--port", type=int, default=2000, help="CARLA server port")
    ap.add_argument("--carla-root", default="C:/CARLA_0.9.15", help="Path to CARLA installation directory")
    ap.add_argument("--weights", default="best.pt", help="Path to YOLO weights (.pt, .onnx, .engine)")
    ap.add_argument("--tracker", default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"])
    ap.add_argument("--lanes", default="classical", choices=["classical", "seg", "none"])
    ap.add_argument("--no-depth", action="store_true", help="Disable depth estimation")
    ap.add_argument("--show-depth-pip", action="store_true", default=True, help="Show depth inset in top-right corner")
    ap.add_argument("--out", default="outputs/carla_demo.mp4", help="Output MP4 recording path")
    ap.add_argument("--width", type=int, default=960, help="Camera width")
    ap.add_argument("--height", type=int, default=540, help="Camera height")
    ap.add_argument("--fov", type=float, default=90.0, help="Camera field of view")
    ap.add_argument("--num-vehicles", type=int, default=25, help="Number of NPC traffic vehicles")
    ap.add_argument("--num-walkers", type=int, default=15, help="Number of NPC pedestrians")
    ap.add_argument("--brake-distance", type=float, default=8.0, help="Emergency brake trigger threshold (m)")
    ap.add_argument("--max-frames", type=int, default=500, help="Max frames to record (0 = until 'q' pressed)")
    ap.add_argument("--no-display", action="store_true", help="Headless mode (disable cv2.imshow)")
    ap.add_argument("--device", default=None, help="Inference device (0, cpu)")
    a = ap.parse_args()

    carla = find_and_import_carla(a.carla_root)
    if carla is None:
        print("\n" + "=" * 65)
        print(" [ERROR] 'carla' Python package was not found!")
        print("=" * 65)
        print("\nHow to fix this on Windows:")
        print("1. CARLA 0.9.15 provides its Python API inside its installation folder:")
        print(f"   {a.carla_root}\\PythonAPI\\carla\\dist\\")
        print("\n2. To install it directly into your Python environment:")
        print(f"   pip install {a.carla_root}\\PythonAPI\\carla\\dist\\carla-0.9.15-cp310-cp310-win_amd64.whl")
        print("   (Or specify the path with --carla-root /path/to/carla)")
        print("\nNote: CARLA 0.9.15 is compiled for Python 3.10. If you are running Python 3.15,")
        print("      it will not load because of C++ ABI mismatch. Use Python 3.10.")
        print("=" * 65 + "\n")
        sys.exit(1)

    print(f"Connecting to CARLA at {a.host}:{a.port}...")
    try:
        client = carla.Client(a.host, a.port)
        client.set_timeout(20.0)
        world = client.get_world()
    except Exception as e:
        print(f"Failed to connect to CARLA server at {a.host}:{a.port}: {e}")
        print("Make sure CarlaUE4.exe is running!")
        sys.exit(1)

    bp_lib = world.get_blueprint_library()
    spawns = world.get_map().get_spawn_points()
    random.shuffle(spawns)

    tm = client.get_trafficmanager()
    tm_port = tm.get_port()

    actors = []
    frame_queue = queue.Queue(maxsize=2)

    try:
        # 1. Spawn Ego Vehicle
        ego_bp = bp_lib.filter("vehicle.tesla.model3")[0]
        ego = None
        for sp in spawns:
            ego = world.try_spawn_actor(ego_bp, sp)
            if ego is not None:
                actors.append(ego)
                ego.set_autopilot(True, tm_port)
                print(f"Spawned ego vehicle at {sp.location}")
                break
        if ego is None:
            raise RuntimeError("Failed to spawn ego vehicle.")

        # 2. Spawn NPC traffic
        v_bps = bp_lib.filter("vehicle.*")
        for sp in spawns[1:1 + a.num_vehicles]:
            v = world.try_spawn_actor(random.choice(v_bps), sp)
            if v:
                v.set_autopilot(True, tm_port)
                actors.append(v)

        # 3. Spawn Pedestrians
        w_bps = bp_lib.filter("walker.pedestrian.*")
        for _ in range(a.num_walkers):
            loc = world.get_random_location_from_navigation()
            if loc:
                w = world.try_spawn_actor(random.choice(w_bps), carla.Transform(loc))
                if w:
                    actors.append(w)

        # 4. Attach Camera Sensor
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(a.width))
        cam_bp.set_attribute("image_size_y", str(a.height))
        cam_bp.set_attribute("fov", str(a.fov))

        cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=1.6, z=1.7)), attach_to=ego)
        actors.append(cam)

        def on_image(img):
            arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)[:, :, :3]
            if frame_queue.full():
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    pass
            frame_queue.put(arr.copy())

        cam.listen(on_image)

        # 5. Initialize Perception Stack
        print(f"Loading PerceptionStack ({a.weights})...")
        stack = PerceptionStack(
            weights=a.weights,
            tracker=a.tracker,
            depth=not a.no_depth,
            lanes=a.lanes,
            hfov_deg=a.fov,
            show_depth_pip=a.show_depth_pip,
            device=a.device
        )

        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(a.out, fourcc, 20.0, (a.width, a.height))

        print(f"\nSimulation running! Recording to {a.out}...")
        print("Press 'q' in the preview window to exit.\n")

        braking = False
        frame_count = 0

        while True:
            try:
                frame = frame_queue.get(timeout=2.0)
            except queue.Empty:
                continue

            frame_count += 1
            if a.max_frames and frame_count > a.max_frames:
                break

            # Run Perception
            out_frame, dets, timings = stack(frame)
            writer.write(out_frame)

            # Emergency Braking logic
            h, w = frame.shape[:2]
            near = PerceptionStack.nearest_in_path(dets, w, h)
            too_close = near is not None and 0.0 < near < a.brake_distance

            if too_close and not braking:
                braking = True
                ego.set_autopilot(False)
                print(f"[CARLA ACTION] EMERGENCY BRAKE! Obstacle detected at {near:.1f} m")

            if braking:
                if too_close:
                    ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=False))
                else:
                    braking = False
                    ego.set_autopilot(True, tm_port)
                    print(f"[CARLA ACTION] Path clear. Autopilot resumed.")

            if not a.no_display:
                cv2.imshow("CARLA Autonomous Driving Perception Stack", out_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        print("\nCleaning up simulation actors...")
        if "cam" in locals() and cam:
            cam.stop()
        for act in actors:
            if act.is_alive:
                act.destroy()
        if "writer" in locals() and writer:
            writer.release()
        cv2.destroyAllWindows()
        print(f"Recorded demo saved to: {a.out}")


if __name__ == "__main__":
    main()
