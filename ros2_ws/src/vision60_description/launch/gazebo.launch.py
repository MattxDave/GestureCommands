"""Launch Vision Q60 in Gazebo Harmonic with ROS2 bridge."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_dir = get_package_share_directory("vision60_description")

    xacro_file = os.path.join(pkg_dir, "urdf", "vision60.urdf.xacro")
    world_file = os.path.join(pkg_dir, "worlds", "vision60_world.sdf")

    robot_description = ParameterValue(
        Command(["xacro ", xacro_file]), value_type=str
    )

    return LaunchDescription(
        [
            # --- Gazebo Harmonic ---
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(
                        get_package_share_directory("ros_gz_sim"),
                        "launch",
                        "gz_sim.launch.py",
                    )
                ),
                launch_arguments={"gz_args": f"-r {world_file}"}.items(),
            ),
            # --- Spawn robot ---
            Node(
                package="ros_gz_sim",
                executable="create",
                arguments=[
                    "-name", "vision60",
                    "-topic", "robot_description",
                    "-x", "0", "-y", "0", "-z", "0.35",
                ],
                output="screen",
            ),
            # --- Robot state publisher ---
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                parameters=[{"robot_description": robot_description}],
                output="screen",
            ),
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                arguments=[
                    "/vision60/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
                    "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
                ],
                output="screen",
            ),
        ]
    )
