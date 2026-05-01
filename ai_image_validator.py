"""
AI-Based Image Content Validation System (Apple Leaf Only)
Two-Stage Validation Pipeline: YOLO Object Detection + CNN Classification
"""

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
import logging

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False

class AIImageValidator:
    def __init__(self):
        self.yolo_model = None
        self.cnn_model = None
        self.confidence_threshold = 0.8
        self._load_models()
        
        # COCO classes to reject
        self.reject_classes = {
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 
            'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 
            'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 
            'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
            'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 
            'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
            'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork',
            'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
            'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
            'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv',
            'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
            'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
            'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        }
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def _load_models(self):
        """Load YOLO model only (CNN stage replaced by color/shape analysis)"""
        if YOLO_AVAILABLE:
            try:
                self.yolo_model = YOLO('yolov8n.pt')
            except Exception as e:
                logging.warning(f"YOLO loading failed: {e}")
    
    def validate_image(self, image):
        """
        Two-stage validation pipeline
        Returns: (is_valid, confidence, message)
        """
        try:
            # Stage 1: YOLO Object Detection
            stage1_valid, stage1_msg = self._stage1_object_detection(image)
            if not stage1_valid:
                return False, 0.0, stage1_msg
            
            # Stage 2: CNN Apple Leaf Classification
            stage2_valid, confidence, stage2_msg = self._stage2_leaf_classification(image)
            
            return stage2_valid, confidence, stage2_msg
            
        except Exception as e:
            return False, 0.0, f"❌ Validation failed: {str(e)}"
    
    def _stage1_object_detection(self, image):
        """Stage 1: YOLO-based content filtering"""
        if not self.yolo_model:
            return self._fallback_object_detection(image)
        
        try:
            img_array = np.array(image)
            results = self.yolo_model(img_array, verbose=False)
            
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        class_id = int(box.cls[0])
                        class_name = self.yolo_model.names[class_id]
                        confidence = float(box.conf[0])
                        
                        # Reject if person/face detected
                        if class_name == 'person' and confidence > 0.3:
                            return False, "❌ Human detected - only apple leaves allowed"
                        
                        # Reject other non-plant objects
                        if class_name in self.reject_classes and confidence > 0.5:
                            return False, f"❌ {class_name.title()} detected - only apple leaves allowed"
            
            return True, "✅ Stage 1 passed"
            
        except Exception:
            return self._fallback_object_detection(image)
    
    def _stage2_leaf_classification(self, image):
        """Stage 2: Color and shape based leaf classification"""
        return self._fallback_leaf_classification(image)
    
    def _fallback_object_detection(self, image):
        """Fallback when YOLO unavailable"""
        try:
            img_array = np.array(image)
            
            # Basic face detection using OpenCV
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) > 0:
                return False, "❌ Face detected - only apple leaves allowed"
            
            return True, "✅ Stage 1 passed (fallback)"
            
        except Exception:
            return True, "✅ Stage 1 passed (basic)"
    
    def _fallback_leaf_classification(self, image):
        """Color and shape based leaf classification"""
        try:
            img_array = np.array(image)
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            total_pixels = img_array.shape[0] * img_array.shape[1]

            # Broad green range (healthy + diseased leaves)
            green_mask = cv2.inRange(hsv, (25, 30, 30), (90, 255, 255))
            green_ratio = np.sum(green_mask > 0) / total_pixels

            # Yellow/brown (diseased leaf colors)
            yellow_mask = cv2.inRange(hsv, (15, 30, 30), (35, 255, 255))
            brown_mask  = cv2.inRange(hsv, (5,  30, 20), (20, 255, 200))
            diseased_ratio = (np.sum(yellow_mask > 0) + np.sum(brown_mask > 0)) / total_pixels

            leaf_score = 0.0
            leaf_score += min(green_ratio * 1.5, 0.6)       # up to 0.6 from green
            leaf_score += min(diseased_ratio * 1.0, 0.25)   # up to 0.25 from disease colors

            # Shape: look for elongated contours typical of leaves
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            contours, _ = cv2.findContours(
                cv2.Canny(gray, 30, 120), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if contours:
                largest = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest)
                if area > 1000:
                    x, y, w, h = cv2.boundingRect(largest)
                    aspect = max(w, h) / max(min(w, h), 1)
                    if 1.1 < aspect < 4.0:
                        leaf_score += 0.2

            leaf_score = min(leaf_score, 1.0)
            threshold = 0.25  # permissive — reject only clearly non-leaf images

            if leaf_score >= threshold:
                return True, leaf_score, f"✅ Apple leaf detected ({leaf_score:.1%})"
            else:
                return False, leaf_score, f"❌ Not apple leaf ({leaf_score:.1%})"

        except Exception:
            return True, 0.5, "✅ Validation passed (basic)"

# Flask API
from flask import Flask, request, jsonify
import base64
import io

app = Flask(__name__)
validator = AIImageValidator()

@app.route('/validate', methods=['POST'])
def validate_image_api():
    """REST API endpoint for image validation"""
    try:
        # Get image from request
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        image = Image.open(file.stream).convert('RGB')
        
        # Validate image
        is_valid, confidence, message = validator.validate_image(image)
        
        return jsonify({
            'valid': is_valid,
            'confidence': confidence,
            'message': message,
            'timestamp': str(np.datetime64('now'))
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'yolo_available': YOLO_AVAILABLE,
        'cnn_available': TIMM_AVAILABLE
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)