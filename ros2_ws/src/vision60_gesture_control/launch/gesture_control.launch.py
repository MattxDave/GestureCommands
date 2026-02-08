"""Launch gesture bridge + optionally the Gazebo sim."""
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    desc_pkg = get_package_share_directory("vision60_description")

    return LaunchDescription(
        [
            # Start Gazebo + robot
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(desc_pkg, "launch", "gazebo.launch.py")
                )
            ),
            # Start gesture bridge node
            Node(
                package="vision60_gesture_control",
                executable="gesture_bridge",
                name="gesture_bridge",
                output="screen",
            ),
        ]
    )
