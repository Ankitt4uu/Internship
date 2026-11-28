"""ROS2 Mock Camera Node: Replays a video file or test sequence as /carla/ego/camera/image_raw
and simulates vehicle response to /perception/obstacle_distance.

Useful for testing and evaluating the ROS2 perception pipeline without launching CARLA.
"""
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32


class MockCameraNode(Node):
    def __init__(self):
        super().__init__("mock_camera_node")
        self.declare_parameter("source", "data/sample_drive.mp4")
        self.declare_parameter("fps", 20.0)
        self.declare_parameter("loop", True)
        self.declare_parameter("brake_distance", 8.0)

        p = lambda n: self.get_parameter(n).value

        self.source = p("source")
        self.fps = p("fps")
        self.loop = p("loop")
        self.brake_distance = p("brake_distance")
        self.bridge = CvBridge()

        self.pub = self.create_publisher(Image, "/carla/ego/camera/image_raw", 1)
        self.sub_dist = self.create_subscription(Float32, "/perception/obstacle_distance", self.on_obstacle, 10)

        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            self.get_logger().warn(f"Could not open source {self.source}; falling back to synthetic frames.")
            self.cap = None

        self.timer = self.create_timer(1.0 / self.fps, self.timer_callback)
        self.get_logger().info(f"Mock Camera Node publishing frames at {self.fps} FPS")

    def timer_callback(self):
        frame = None
        if self.cap is not None:
            ok, frame = self.cap.read()
            if not ok and self.loop:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()

        if frame is None:
            # Generate synthetic test frame
            frame = np.full((540, 960, 3), 70, dtype=np.uint8)
            cv2.line(frame, (200, 540), (430, 300), (255, 255, 255), 8)
            cv2.line(frame, (760, 540), (530, 300), (0, 220, 255), 8)

        msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "mock_camera_frame"
        self.pub.publish(msg)

    def on_obstacle(self, msg: Float32):
        if 0.0 < msg.data < self.brake_distance:
            self.get_logger().warn(f"[MOCK VEHICLE] EMERGENCY BRAKE TRIGGERED! Obstacle at {msg.data:.1f} m")

    def destroy_node(self):
        if self.cap is not None:
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = MockCameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
