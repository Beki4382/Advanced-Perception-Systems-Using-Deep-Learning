#!/usr/bin/env python3
"""
Sensor Data Preprocessor Node for Lab2
Preprocesses camera and depth sensor data for deep learning models.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from cv_bridge import CvBridge
import cv2
import numpy as np


class SensorPreprocessorNode(Node):
    """
    ROS 2 Node for preprocessing sensor data.
    
    Subscribes to: /camera/image_raw (sensor_msgs/Image)
                   /camera/depth/image_raw (sensor_msgs/Image)
    
    Publishes to:  /camera/image_preprocessed (sensor_msgs/Image)
                   /camera/depth_colorized (sensor_msgs/Image)
    """

    def __init__(self):
        super().__init__('sensor_preprocessor')
        
        # Parameters
        self.declare_parameter('target_width', 640)
        self.declare_parameter('target_height', 480)
        self.declare_parameter('normalize', True)
        
        self.target_width = self.get_parameter('target_width').get_parameter_value().integer_value
        self.target_height = self.get_parameter('target_height').get_parameter_value().integer_value
        self.normalize = self.get_parameter('normalize').get_parameter_value().bool_value
        
        # CV Bridge
        self.bridge = CvBridge()
        
        # Subscribers
        self.rgb_sub = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.rgb_callback,
            10
        )
        self.depth_sub = self.create_subscription(
            Image,
            '/camera/depth/image_raw',
            self.depth_callback,
            10
        )
        
        # Publishers
        self.preprocessed_pub = self.create_publisher(
            Image,
            '/camera/image_preprocessed',
            10
        )
        self.depth_colorized_pub = self.create_publisher(
            Image,
            '/camera/depth_colorized',
            10
        )
        
        self.get_logger().info('Sensor Preprocessor Node started')
        self.get_logger().info(f'Target size: {self.target_width}x{self.target_height}')

    def rgb_callback(self, msg: Image):
        """Preprocess RGB image for deep learning models."""
        try:
            # Convert to OpenCV format
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            
            # Resize to target dimensions
            preprocessed = cv2.resize(cv_image, (self.target_width, self.target_height))
            
            # Optional: Apply normalization (for visualization, keep 0-255)
            # Actual normalization for model inference happens in the detector nodes
            
            # Apply slight Gaussian blur to reduce noise
            preprocessed = cv2.GaussianBlur(preprocessed, (3, 3), 0)
            
            # Publish preprocessed image
            preprocessed_msg = self.bridge.cv2_to_imgmsg(preprocessed, encoding='bgr8')
            preprocessed_msg.header = msg.header
            self.preprocessed_pub.publish(preprocessed_msg)
            
        except Exception as e:
            self.get_logger().error(f'Error preprocessing RGB image: {str(e)}')

    def depth_callback(self, msg: Image):
        """Colorize depth image for visualization."""
        try:
            # Convert depth image
            if msg.encoding == '32FC1':
                depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
            elif msg.encoding == '16UC1':
                depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='16UC1')
                depth_image = depth_image.astype(np.float32) / 1000.0  # Convert mm to meters
            else:
                depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            
            # Handle invalid depth values
            depth_image = np.nan_to_num(depth_image, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Normalize depth to 0-255 for visualization
            depth_min = 0.1  # meters
            depth_max = 10.0  # meters
            depth_normalized = np.clip(depth_image, depth_min, depth_max)
            depth_normalized = ((depth_normalized - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8)
            
            # Apply colormap for better visualization
            depth_colorized = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
            
            # Resize to target dimensions
            depth_colorized = cv2.resize(depth_colorized, (self.target_width, self.target_height))
            
            # Publish colorized depth
            depth_msg = self.bridge.cv2_to_imgmsg(depth_colorized, encoding='bgr8')
            depth_msg.header = msg.header
            self.depth_colorized_pub.publish(depth_msg)
            
        except Exception as e:
            self.get_logger().error(f'Error processing depth image: {str(e)}')


def main(args=None):
    rclpy.init(args=args)
    node = SensorPreprocessorNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

