#!/usr/bin/env python3
"""
Launch Gazebo simulation only (for testing sensors).
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess


def generate_launch_description():
    pkg_dir = get_package_share_directory('perception_lab')
    world_file = os.path.join(pkg_dir, 'worlds', 'perception_world.sdf')
    
    return LaunchDescription([
        ExecuteProcess(
            cmd=['gz', 'sim', '-r', world_file],
            output='screen'
        ),
    ])

