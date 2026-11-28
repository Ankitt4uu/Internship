"""ROS2 Node: Spawns ego vehicle + camera sensor in CARLA simulator, publishes video frames,
and actuates emergency braking when obstacle warnings are received from perception_node.

Publishes:
  /carla/ego/camera/image_raw (sensor_msgs/Image, bgr8)
Subscribes:
  /perception/obstacle_distance (std_msgs/Float32) -> Triggers emergency brake if < brake_distance
"""
import queue
import random
import time
from typing import List

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32


class CarlaCameraNode(Node):
    def __init__(self):
        super().__init__("carla_camera_node")
        self.declare_parameter("host", "localhost")
        self.declare_parameter("port", 2000)
        self.declare_parameter("width", 960)
        self.declare_parameter("height", 540)
        self.declare_parameter("fov", 90.0)
        self.declare_parameter("fps", 20.0)
        self.declare_parameter("num_vehicles", 25)
        self.declare_parameter("num_walkers", 15)
        self.declare_parameter("brake_distance", 8.0)

        p = lambda n: self.get_parameter(n).value

        self.bridge = CvBridge()
        self.pub = self.create_publisher(Image, "/carla/ego/camera/image_raw", 1)
        self.create_subscription(Float32, "/perception/obstacle_distance", self.on_obstacle, 1)

        self.brake_distance = p("brake_distance")
        self.braking = False
        self.actors: List = []
        self.frames = queue.Queue(maxsize=2)

        import carla
        self.carla = carla
        self.get_logger().info(f"Connecting to CARLA Simulator at {p('host')}:{p('port')}...")
        self.client = carla.Client(p("host"), p("port"))
        self.client.set_timeout(20.0)
        self.world = self.client.get_world()

        bp = self.world.get_blueprint_library()
        spawns = self.world.get_map().get_spawn_points()
        random.shuffle(spawns)

        self.tm = self.client.get_trafficmanager()
        self.tm_port = self.tm.get_port()

        # 1. Spawn Ego Vehicle (Tesla Model 3) safely
        ego_bp = bp.filter("vehicle.tesla.model3")[0]
        ego_bp.set_attribute("role_name", "ego")
        self.ego = None
        for sp in spawns:
            self.ego = self.world.try_spawn_actor(ego_bp, sp)
            if self.ego is not None:
                self.actors.append(self.ego)
                self.ego.set_autopilot(True, self.tm_port)
                self.get_logger().info(f"Spawned ego vehicle at {sp.location}")
                break

        if self.ego is None:
            raise RuntimeError("Could not find a free spawn point for ego vehicle in CARLA.")

        # 2. Spawn NPC Traffic Vehicles
        num_vehicles = min(p("num_vehicles"), len(spawns) - 1)
        vehicle_bps = bp.filter("vehicle.*")
        for sp in spawns[1:1 + num_vehicles]:
            v_bp = random.choice(vehicle_bps)
            v = self.world.try_spawn_actor(v_bp, sp)
            if v:
                v.set_autopilot(True, self.tm_port)
                self.actors.append(v)

        # 3. Spawn Pedestrians / Walkers
        walker_bps = bp.filter("walker.pedestrian.*")
        for _ in range(p("num_walkers")):
            loc = self.world.get_random_location_from_navigation()
            if loc:
                w = self.world.try_spawn_actor(random.choice(walker_bps), carla.Transform(loc))
                if w:
                    self.actors.append(w)

        # 4. Attach RGB Camera to Ego Vehicle
        cam_bp = bp.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(p("width")))
        cam_bp.set_attribute("image_size_y", str(p("height")))
        cam_bp.set_attribute("fov", str(p("fov")))

        # Mount camera on hood / windshield
        cam_transform = carla.Transform(carla.Location(x=1.6, z=1.7))
        self.cam = self.world.spawn_actor(cam_bp, cam_transform, attach_to=self.ego)
        self.actors.append(self.cam)
        self.cam.listen(self.on_image)

        # Publish timer
        self.timer = self.create_timer(1.0 / p("fps"), self.publish_frame)
        self.get_logger().info("CARLA Camera Node fully initialized and streaming.")

    def on_image(self, img):
        """CARLA background sensor thread callback."""
        # Convert CARLA BGRA raw buffer into BGR numpy array
        arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)[:, :, :3]
        if self.frames.full():
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
        self.frames.put(arr.copy())

    def publish_frame(self):
        """Publish latest camera frame to ROS2 image topic."""
        try:
            frame = self.frames.get_nowait()
        except queue.Empty:
            return

        msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "ego_camera_frame"
        self.pub.publish(msg)

    def on_obstacle(self, msg: Float32):
        """Emergency braking callback when obstacle is detected in ego path."""
        dist = msg.data
        too_close = 0.0 < dist < self.brake_distance

        if too_close and not self.braking:
            self.braking = True
            self.ego.set_autopilot(False)
            self.get_logger().warn(f"EMERGENCY BRAKE: Obstacle detected at {dist:.1f} m (< {self.brake_distance} m)")

        if self.braking:
            if too_close:
                # Apply full brake
                self.ego.apply_control(self.carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=False))
            else:
                # Obstacle cleared -> release brake and resume autopilot
                self.braking = False
                self.ego.set_autopilot(True, self.tm_port)
                self.get_logger().info("Obstacle cleared. Autopilot resumed.")

    def destroy_node(self):
        self.get_logger().info("Cleaning up CARLA actors...")
        try:
            if hasattr(self, "cam") and self.cam is not None:
                self.cam.stop()
            for actor in self.actors:
                if actor.is_alive:
                    actor.destroy()
        except Exception as e:
            self.get_logger().error(f"Error destroying actors: {e}")
        finally:
            super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CarlaCameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
