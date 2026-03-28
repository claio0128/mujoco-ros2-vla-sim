"""Top-level launch file: starts the full mujoco-ros2-vla-sim system."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_bringup = get_package_share_directory('sim_bringup')
    default_params = os.path.join(pkg_bringup, 'config', 'params.yaml')

    params_arg = DeclareLaunchArgument(
        'params_file',
        default_value=default_params,
        description='Path to the system-wide YAML parameter file',
    )
    params_file = LaunchConfiguration('params_file')

    def node(pkg, exe, **kwargs):
        return Node(
            package=pkg,
            executable=exe,
            name=exe,
            parameters=[params_file],
            output='screen',
            **kwargs,
        )

    return LaunchDescription([
        params_arg,
        node('mujoco_sim',           'sim_node'),
        node('perception_openvla',   'openvla_node'),
        node('ik_solver',            'ik_node'),
        node('vjepa_servoing',       'vjepa_node'),
        node('joint_command_mixer',  'mixer_node'),
    ])
