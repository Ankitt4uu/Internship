from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("weights", default_value="best.pt"),
        DeclareLaunchArgument("carla_host", default_value="localhost"),
        Node(package="perception_ros", executable="carla_camera_node", output="screen",
             parameters=[{"host": LaunchConfiguration("carla_host")}]),
        Node(package="perception_ros", executable="perception_node", output="screen",
             parameters=[{"weights": LaunchConfiguration("weights")}]),
    ])
