#!/usr/bin/env python3
"""
Mask R-CNN Instance Segmentation Node for Lab2
Subscribes to camera images and publishes segmentation masks.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from cv_bridge import CvBridge
import cv2
import numpy as np

try:
    import torch
    import torchvision
    from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("WARNING: torch/torchvision not installed. Run: pip3 install torch torchvision")


# COCO class names for Mask R-CNN
COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
    'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]


class MaskRCNNSegmenterNode(Node):
    """
    ROS 2 Node for Mask R-CNN instance segmentation.
    
    Subscribes to: /camera/image_raw (sensor_msgs/Image)
    Publishes to:  /camera/segmentation (sensor_msgs/Image) - segmentation mask overlay
                   /camera/segmentation_detections (vision_msgs/Detection2DArray)
    """

    def __init__(self):
        super().__init__('maskrcnn_segmenter')
        
        # Parameters
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('mask_threshold', 0.5)
        self.declare_parameter('input_topic', '/camera/image_raw')
        
        self.conf_threshold = self.get_parameter('confidence_threshold').get_parameter_value().double_value
        self.mask_threshold = self.get_parameter('mask_threshold').get_parameter_value().double_value
        input_topic = self.get_parameter('input_topic').get_parameter_value().string_value
        
        # CV Bridge
        self.bridge = CvBridge()
        
        # Load Mask R-CNN model
        if TORCH_AVAILABLE:
            self.get_logger().info('Loading Mask R-CNN model...')
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.get_logger().info(f'Using device: {self.device}')
            
            weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
            self.model = maskrcnn_resnet50_fpn(weights=weights)
            self.model.to(self.device)
            self.model.eval()
            
            self.transform = weights.transforms()
            self.get_logger().info('Mask R-CNN model loaded successfully!')
        else:
            self.model = None
            self.get_logger().error('PyTorch not available. Install with: pip3 install torch torchvision')
        
        # Subscribers
        self.image_sub = self.create_subscription(
            Image,
            input_topic,
            self.image_callback,
            10
        )
        
        # Publishers
        self.segmentation_pub = self.create_publisher(
            Image,
            '/camera/segmentation',
            10
        )
        self.detection_pub = self.create_publisher(
            Detection2DArray,
            '/camera/segmentation_detections',
            10
        )
        
        # Color palette for visualization
        np.random.seed(42)
        self.colors = np.random.randint(0, 255, (len(COCO_CLASSES), 3), dtype=np.uint8)
        
        self.get_logger().info(f'Mask R-CNN Segmenter Node started. Listening on {input_topic}')

    def image_callback(self, msg: Image):
        """Process incoming image and perform instance segmentation."""
        if self.model is None:
            return
        
        try:
            # Convert ROS Image to OpenCV format
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            original_image = cv_image.copy()
            
            # Convert to RGB and tensor
            rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            
            # Normalize and convert to tensor
            image_tensor = torch.from_numpy(rgb_image).permute(2, 0, 1).float() / 255.0
            image_tensor = image_tensor.unsqueeze(0).to(self.device)
            
            # Run inference
            with torch.no_grad():
                predictions = self.model(image_tensor)[0]
            
            # Process predictions
            boxes = predictions['boxes'].cpu().numpy()
            labels = predictions['labels'].cpu().numpy()
            scores = predictions['scores'].cpu().numpy()
            masks = predictions['masks'].cpu().numpy()
            
            # Create Detection2DArray message
            detections_msg = Detection2DArray()
            detections_msg.header = msg.header
            
            # Create overlay image
            overlay = original_image.copy()
            
            # Filter by confidence and draw
            for i, score in enumerate(scores):
                if score >= self.conf_threshold:
                    # Get mask
                    mask = masks[i, 0] > self.mask_threshold
                    color = self.colors[labels[i]].tolist()
                    
                    # Apply mask overlay
                    overlay[mask] = overlay[mask] * 0.5 + np.array(color) * 0.5
                    
                    # Draw bounding box
                    x1, y1, x2, y2 = boxes[i].astype(int)
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw label
                    label_text = f"{COCO_CLASSES[labels[i]]}: {score:.2f}"
                    cv2.putText(overlay, label_text, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    # Create Detection2D message
                    detection = Detection2D()
                    detection.header = msg.header
                    detection.bbox.center.position.x = float((x1 + x2) / 2)
                    detection.bbox.center.position.y = float((y1 + y2) / 2)
                    detection.bbox.size_x = float(x2 - x1)
                    detection.bbox.size_y = float(y2 - y1)
                    
                    hypothesis = ObjectHypothesisWithPose()
                    hypothesis.hypothesis.class_id = COCO_CLASSES[labels[i]]
                    hypothesis.hypothesis.score = float(score)
                    detection.results.append(hypothesis)
                    
                    detections_msg.detections.append(detection)
            
            # Publish segmentation overlay
            seg_msg = self.bridge.cv2_to_imgmsg(overlay.astype(np.uint8), encoding='bgr8')
            seg_msg.header = msg.header
            self.segmentation_pub.publish(seg_msg)
            
            # Publish detections
            self.detection_pub.publish(detections_msg)
            
            if len(detections_msg.detections) > 0:
                self.get_logger().info(f'Segmented {len(detections_msg.detections)} objects')
                
        except Exception as e:
            self.get_logger().error(f'Error processing image: {str(e)}')


def main(args=None):
    rclpy.init(args=args)
    node = MaskRCNNSegmenterNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

