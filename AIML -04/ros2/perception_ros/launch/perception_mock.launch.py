from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("weights", default_value="best.pt", help="Path to YOLO weights (.pt, .onnx, .engine)"),
        DeclareLaunchArgument("source", default_value="data/sample_drive.mp4", help="Video source path"),
        Node(
            package="perception_ros",
            executable="mock_camera_node",
            output="screen",
            parameters=[{"source": LaunchConfiguration("source")}]
        ),
        Node(
            package="perception_ros",
            executable="perception_node",
            output="screen",
            parameters=[{"weights": LaunchConfiguration("weights")}]
        ),
    ])
