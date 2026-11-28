"""ROS2 Node: Consumes camera stream from CARLA, executes the PerceptionStack,
publishes annotated visual stream, structured JSON detections, and obstacle distance.

Subscribes:
  /carla/ego/camera/image_raw (sensor_msgs/Image)
Publishes:
  /perception/image_annotated (sensor_msgs/Image)
  /perception/detections (std_msgs/String - JSON)
  /perception/obstacle_distance (std_msgs/Float32)
"""
import json
import os

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, String

from perception_stack import PerceptionStack


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("perception_node")
        self.declare_parameter("weights", "best.pt")
        self.declare_parameter("tracker", "bytetrack.yaml")
        self.declare_parameter("hfov", 90.0)
        self.declare_parameter("lanes", "classical")
        self.declare_parameter("depth", True)
        self.declare_parameter("show_depth_pip", True)
        self.declare_parameter("record_path", "outputs/carla_demo.mp4")
        self.declare_parameter("record_fps", 20.0)
        self.declare_parameter("device", "")

        g = lambda n: self.get_parameter(n).value

        weights = g("weights")
        dev = g("device") if g("device") else None

        self.get_logger().info(f"Initializing PerceptionStack with weights: {weights}")
        self.stack = PerceptionStack(
            weights=weights,
            tracker=g("tracker"),
            depth=g("depth"),
            lanes=g("lanes"),
            hfov_deg=g("hfov"),
            show_depth_pip=g("show_depth_pip"),
            device=dev
        )

        self.bridge = CvBridge()
        self.record_path = g("record_path")
        self.record_fps = g("record_fps")
        self.writer = None

        self.pub_annotated = self.create_publisher(Image, "/perception/image_annotated", 1)
        self.pub_detections = self.create_publisher(String, "/perception/detections", 10)
        self.pub_distance = self.create_publisher(Float32, "/perception/obstacle_distance", 10)

        self.sub_raw = self.create_subscription(
            Image,
            "/carla/ego/camera/image_raw",
            self.image_callback,
            1
        )
        self.get_logger().info("Perception Node ready and listening for camera frames.")

    def image_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().error(f"cv_bridge conversion error: {e}")
            return

        h, w = frame.shape[:2]
        out, dets, timings = self.stack(frame)

        # 1. Evaluate distance to closest obstacle in path
        near_dist = PerceptionStack.nearest_in_path(dets, w, h)
        dist_val = float(near_dist) if near_dist is not None else 0.0
        self.pub_distance.publish(Float32(data=dist_val))

        # 2. Publish detections JSON
        det_payload = {
            "stamp_sec": msg.header.stamp.sec,
            "stamp_nanosec": msg.header.stamp.nanosec,
            "nearest_obstacle_m": near_dist,
            "detections": dets,
            "timings_ms": timings
        }
        self.pub_detections.publish(String(data=json.dumps(det_payload)))

        # 3. Publish annotated image
        try:
            ann_msg = self.bridge.cv2_to_imgmsg(out, encoding="bgr8")
            ann_msg.header = msg.header
            self.pub_annotated.publish(ann_msg)
        except Exception as e:
            self.get_logger().error(f"cv_bridge output error: {e}")

        # 4. Record to demo MP4 video
        if self.record_path:
            if self.writer is None:
                os.makedirs(os.path.dirname(self.record_path) or ".", exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self.writer = cv2.VideoWriter(self.record_path, fourcc, self.record_fps, (out.shape[1], out.shape[0]))
                self.get_logger().info(f"Started recording demo video to: {self.record_path}")
            self.writer.write(out)

    def destroy_node(self):
        if self.writer is not None:
            self.writer.release()
            self.get_logger().info(f"Saved demo video to: {self.record_path}")
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
