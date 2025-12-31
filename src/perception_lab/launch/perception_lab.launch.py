#!/usr/bin/env python3
"""
Launch file for Lab2: Advanced Perception Systems
Launches Gazebo, ROS-GZ bridge, RViz2, and perception nodes.
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    # Get package directory
    pkg_dir = get_package_share_directory('perception_lab')
    
    # Paths
    world_file = os.path.join(pkg_dir, 'worlds', 'perception_world.sdf')
    rviz_config = os.path.join(pkg_dir, 'rviz', 'perception.rviz')
    urdf_file = os.path.join(pkg_dir, 'models', 'robot.urdf')
    
    with open(urdf_file, 'r') as infp:
        robot_desc = infp.read()
    
    # Launch arguments
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    
    # Robot State Publisher
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'robot_description': robot_desc
        }]
    )

    # Gazebo simulation
    gazebo = ExecuteProcess(
        cmd=['gz', 'sim', '-r', world_file],
        output='screen'
    )
    
    # ROS-GZ Bridge for camera topics and TF
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='ros_gz_bridge',
        parameters=[{'use_sim_time': use_sim_time}],
        arguments=[
            '/camera/image_raw@sensor_msgs/msg/Image@gz.msgs.Image',
            '/camera/depth/image_raw@sensor_msgs/msg/Image@gz.msgs.Image',
            '/camera/camera_info@sensor_msgs/msg/CameraInfo@gz.msgs.CameraInfo',
            '/model/camera_robot/pose@tf2_msgs/msg/TFMessage@gz.msgs.Pose_V',
        ],
        output='screen'
    )
    
    # Sensor Preprocessor Node
    preprocessor = Node(
        package='perception_lab',
        executable='sensor_preprocessor',
        name='sensor_preprocessor',
        parameters=[{'use_sim_time': use_sim_time}],
        output='screen'
    )
    
    # YOLO Detector Node
    yolo_detector = Node(
        package='perception_lab',
        executable='yolo_detector',
        name='yolo_detector',
        parameters=[
            {'use_sim_time': use_sim_time},
            {'model_name': 'yolov8n.pt'},
            {'confidence_threshold': 0.5},
        ],
        output='screen'
    )
    
    # Mask R-CNN Segmenter Node  
    maskrcnn_segmenter = Node(
        package='perception_lab',
        executable='maskrcnn_segmenter',
        name='maskrcnn_segmenter',
        parameters=[
            {'use_sim_time': use_sim_time},
            {'confidence_threshold': 0.5},
        ],
        output='screen'
    )
    
    # RViz2
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config] if os.path.exists(rviz_config) else [],
        parameters=[{'use_sim_time': use_sim_time}],
        output='screen'
    )
    
    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation time'
        ),
        gazebo,
        bridge,
        robot_state_publisher,
        preprocessor,
        # Uncomment to run detection nodes (requires pip packages):
        # yolo_detector,
        # maskrcnn_segmenter,
        rviz,
    ])

