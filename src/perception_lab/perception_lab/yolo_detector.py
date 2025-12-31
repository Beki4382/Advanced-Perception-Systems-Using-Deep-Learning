#!/usr/bin/env python3
"""
YOLOv5 Object Detection Node for Lab2
Subscribes to camera images and publishes detected objects with bounding boxes.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from std_msgs.msg import Header
from cv_bridge import CvBridge
import cv2
import numpy as np

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("WARNING: ultralytics not installed. Run: pip3 install ultralytics")


class YOLODetectorNode(Node):
    """
    ROS 2 Node for YOLOv5 object detection.
    
    Subscribes to: /camera/image_raw (sensor_msgs/Image)
    Publishes to:  /camera/detections (vision_msgs/Detection2DArray)
                   /camera/detection_image (sensor_msgs/Image) - annotated image
    """

    def __init__(self):
        super().__init__('yolo_detector')
        
        # Parameters
        self.declare_parameter('model_name', 'yolov8n.pt')  # YOLOv8 nano (fast)
        self.declare_parameter('confidence_threshold', 0.1)  # Lower threshold to detect more objects
        self.declare_parameter('input_topic', '/camera/image_raw')
        self.declare_parameter('output_topic', '/camera/detections')
        
        model_name = self.get_parameter('model_name').get_parameter_value().string_value
        self.conf_threshold = self.get_parameter('confidence_threshold').get_parameter_value().double_value
        input_topic = self.get_parameter('input_topic').get_parameter_value().string_value
        output_topic = self.get_parameter('output_topic').get_parameter_value().string_value
        
        # CV Bridge for image conversion
        self.bridge = CvBridge()
        
        # Load YOLO model
        if YOLO_AVAILABLE:
            self.get_logger().info(f'Loading YOLO model: {model_name}')
            self.model = YOLO(model_name)
            self.get_logger().info('YOLO model loaded successfully!')
        else:
            self.model = None
            self.get_logger().error('YOLO not available. Install with: pip3 install ultralytics')
        
        # Subscribers
        self.image_sub = self.create_subscription(
            Image,
            input_topic,
            self.image_callback,
            10
        )
        
        # Publishers
        self.detection_pub = self.create_publisher(
            Detection2DArray,
            output_topic,
            10
        )
        self.annotated_image_pub = self.create_publisher(
            Image,
            '/camera/detection_image',
            10
        )
        
        self.get_logger().info(f'YOLO Detector Node started. Listening on {input_topic}')

    def image_callback(self, msg: Image):
        """Process incoming image and detect objects."""
        if self.model is None:
            return
        
        try:
            # Convert ROS Image to OpenCV format
            try:
                cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            except Exception as bridge_error:
                self.get_logger().error(f'CV Bridge error (likely NumPy issue): {str(bridge_error)}')
                self.get_logger().warn('Try: pip3 install --break-system-packages "numpy<2" --force-reinstall')
                return
            
            # Run YOLO inference
            results = self.model(cv_image, conf=self.conf_threshold, verbose=False)
            
            # Debug: Log raw results
            total_detections = sum(len(r.boxes) if r.boxes is not None else 0 for r in results)
            if total_detections > 0:
                self.get_logger().info(f'YOLO found {total_detections} raw detections (before filtering)')
            
            # Create Detection2DArray message
            detections_msg = Detection2DArray()
            detections_msg.header = msg.header
            
            # Process results
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        detection = Detection2D()
                        detection.header = msg.header
                        
                        # Bounding box (center x, center y, width, height)
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        detection.bbox.center.position.x = float((x1 + x2) / 2)
                        detection.bbox.center.position.y = float((y1 + y2) / 2)
                        detection.bbox.size_x = float(x2 - x1)
                        detection.bbox.size_y = float(y2 - y1)
                        
                        # Class and confidence
                        hypothesis = ObjectHypothesisWithPose()
                        hypothesis.hypothesis.class_id = str(int(box.cls[0].cpu().numpy()))
                        hypothesis.hypothesis.score = float(box.conf[0].cpu().numpy())
                        detection.results.append(hypothesis)
                        
                        detections_msg.detections.append(detection)
                        
                        # Draw on image
                        label = f"{self.model.names[int(box.cls[0])]}: {box.conf[0]:.2f}"
                        cv2.rectangle(cv_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        cv2.putText(cv_image, label, (int(x1), int(y1) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Publish detections
            self.detection_pub.publish(detections_msg)
            
            # Publish annotated image
            annotated_msg = self.bridge.cv2_to_imgmsg(cv_image, encoding='bgr8')
            annotated_msg.header = msg.header
            self.annotated_image_pub.publish(annotated_msg)
            
            if len(detections_msg.detections) > 0:
                self.get_logger().info(f'Detected {len(detections_msg.detections)} objects')
            else:
                self.get_logger().debug('No objects detected in this frame')
                
        except Exception as e:
            self.get_logger().error(f'Error processing image: {str(e)}')


def main(args=None):
    rclpy.init(args=args)
    node = YOLODetectorNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
