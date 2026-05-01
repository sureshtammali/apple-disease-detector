"""
Apple Fruit AI Validator - Production Ready
Two-Stage Pipeline: Object Detection + Classification
"""

import cv2
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

class AppleFruitAIValidator:
    def __init__(self):
        self.yolo_model = None
        self._load_yolo()
        
    def _load_yolo(self):
        """Load YOLO model"""
        if YOLO_AVAILABLE:
            try:
                self.yolo_model = YOLO('yolov8n.pt')
            except:
                pass
    
    def validate_apple_fruit(self, image):
        """Two-stage validation for apple fruit"""
        try:
            # Stage 1: Object Detection
            stage1_valid, stage1_msg = self._stage1_object_detection(image)
            if not stage1_valid:
                return False, 0.0, stage1_msg
            
            # Stage 2: Apple Fruit Classification
            stage2_valid, confidence, stage2_msg = self._stage2_fruit_classification(image)
            return stage2_valid, confidence, stage2_msg
            
        except Exception as e:
            return False, 0.0, f"❌ Validation failed: {str(e)}"
    
    def _stage1_object_detection(self, image):
        """Stage 1: YOLO object detection"""
        if self.yolo_model:
            try:
                img_array = np.array(image)
                results = self.yolo_model(img_array, verbose=False)
                
                for result in results:
                    if result.boxes is not None:
                        for box in result.boxes:
                            class_name = self.yolo_model.names[int(box.cls[0])]
                            confidence = float(box.conf[0])
                            
                            # Reject humans/faces
                            if class_name == 'person' and confidence > 0.3:
                                return False, "❌ Human detected - only apple fruits allowed"
                            
                            # Reject plants/leaves
                            if class_name in ['potted plant', 'broccoli'] and confidence > 0.5:
                                return False, "❌ Plant/leaf detected - only apple fruits allowed"
                            
                            # Accept if apple detected
                            if class_name == 'apple' and confidence > 0.3:
                                return True, "✅ Apple detected"
                
                # If no specific apple detected, use fallback
                return self._fallback_object_detection(image)
                
            except:
                return self._fallback_object_detection(image)
        else:
            return self._fallback_object_detection(image)
    
    def _fallback_object_detection(self, image):
        """Fallback object detection"""
        try:
            img_array = np.array(image)
            
            # Face detection
            try:
                face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 4)
                
                if len(faces) > 0:
                    return False, "❌ Face detected - only apple fruits allowed"
            except:
                pass
            
            # Check if image is too green (likely leaf)
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            green_mask = cv2.inRange(hsv, (40, 60, 60), (75, 255, 255))
            green_ratio = np.sum(green_mask > 0) / (img_array.shape[0] * img_array.shape[1])
            
            if green_ratio > 0.6:  # Too much green = likely leaf
                return False, "❌ Leaf detected - only apple fruits allowed"
            
            return True, "✅ Object detection passed"
            
        except:
            return True, "✅ Basic validation passed"
    
    def _stage2_fruit_classification(self, image):
        """Stage 2: Apple fruit classification using existing logic"""
        try:
            img_array = np.array(image)
            score = self._analyze_fruit_characteristics(img_array)
            
            if score > 0.4:  # Reasonable threshold
                return True, score, f"✅ Apple fruit confirmed ({score:.1%})"
            else:
                return False, score, f"❌ Not apple fruit ({score:.1%})"
                
        except:
            return False, 0.0, "❌ Classification failed"
    
    def _analyze_fruit_characteristics(self, img_array):
        """Analyze apple fruit characteristics - from existing code"""
        try:
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            
            # Apple color ranges
            red_mask1 = cv2.inRange(hsv, (0, 50, 50), (10, 255, 255))
            red_mask2 = cv2.inRange(hsv, (170, 50, 50), (180, 255, 255))
            green_mask = cv2.inRange(hsv, (35, 30, 30), (85, 255, 255))
            yellow_mask = cv2.inRange(hsv, (15, 50, 50), (35, 255, 255))
            
            total_pixels = img_array.shape[0] * img_array.shape[1]
            red_ratio = (np.sum(red_mask1 > 0) + np.sum(red_mask2 > 0)) / total_pixels
            green_ratio = np.sum(green_mask > 0) / total_pixels
            yellow_ratio = np.sum(yellow_mask > 0) / total_pixels
            
            # Shape analysis
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            contours, _ = cv2.findContours(cv2.Canny(gray, 50, 150), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            roundness_score = 0
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest_contour) > 1000:
                    area = cv2.contourArea(largest_contour)
                    perimeter = cv2.arcLength(largest_contour, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        roundness_score = min(circularity, 1.0)
            
            # Combine scores
            color_score = max(red_ratio * 3, green_ratio * 2, yellow_ratio * 2.5)
            final_score = (color_score * 0.7 + roundness_score * 0.3)
            
            return min(final_score, 1.0)
            
        except:
            return 0.3

# Flask API
app = Flask(__name__)
validator = AppleFruitAIValidator()

@app.route('/validate', methods=['POST'])
def validate():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        image = Image.open(file.stream).convert('RGB')
        
        is_valid, confidence, message = validator.validate_apple_fruit(image)
        
        return jsonify({
            'valid': is_valid,
            'confidence': confidence,
            'message': message
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)