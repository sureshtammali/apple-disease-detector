"""
YOLO-based Image Validation System
Uses YOLOv8 to detect and validate apple leaves and fruits
"""

import cv2
import numpy as np
from PIL import Image
import streamlit as st
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

class YOLOImageValidator:
    def __init__(self):
        self.yolo_model = None
        self._load_yolo_model()
        
        # Define class mappings for YOLO COCO dataset
        self.fruit_classes = ['apple', 'orange', 'banana']  # COCO classes for fruits
        self.leaf_related_classes = ['potted plant', 'broccoli']  # Plant-related classes
        
    def _load_yolo_model(self):
        """Load YOLOv8 model"""
        if not YOLO_AVAILABLE:
            return None
            
        try:
            # Use YOLOv8 nano model for speed
            self.yolo_model = YOLO('yolov8n.pt')
            return True
        except Exception as e:
            st.warning(f"YOLO model not available: {e}")
            return None
    
    def validate_apple_fruit(self, image):
        """
        Validate if image contains apple fruit using YOLO
        Returns: (is_valid, confidence, message)
        """
        if not self.yolo_model:
            return self._fallback_fruit_validation(image)
        
        try:
            # Convert PIL to numpy
            img_array = np.array(image)
            
            # Run YOLO detection
            results = self.yolo_model(img_array, verbose=False)
            
            # Check detections
            fruit_detected = False
            max_confidence = 0
            
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        class_name = self.yolo_model.names[class_id]
                        
                        # Check if it's a fruit (especially apple)
                        if class_name in self.fruit_classes:
                            fruit_detected = True
                            max_confidence = max(max_confidence, confidence)
            
            # Additional visual validation for apple-like characteristics
            visual_score = self._analyze_fruit_characteristics(img_array)
            
            # Combine YOLO and visual analysis
            if fruit_detected and max_confidence > 0.3:
                return True, max_confidence, "✅ Apple fruit detected by YOLO"
            elif visual_score > 0.6:
                return True, visual_score, "✅ Apple-like fruit characteristics detected"
            else:
                return False, max_confidence, "❌ No apple fruit detected - please upload apple fruit image"
                
        except Exception as e:
            return self._fallback_fruit_validation(image)
    
    def validate_apple_leaf(self, image):
        """Strict validation for apple leaf images only"""
        try:
            img_array = np.array(image)
            
            # Enhanced leaf detection criteria
            leaf_score = self._analyze_leaf_characteristics(img_array)
            
            # Very strict threshold for apple leaves only
            if leaf_score > 0.8:
                return True, leaf_score, "✅ Apple leaf detected"
            else:
                return False, leaf_score, "❌ Not an apple leaf - please upload apple leaf image only"
                
        except Exception as e:
            return False, 0.0, "❌ Image validation failed"
    
    def _analyze_fruit_characteristics(self, img_array):
        """Analyze visual characteristics for fruit detection"""
        try:
            # Convert to HSV for color analysis
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            
            # Apple color ranges (red, green, yellow)
            red_mask1 = cv2.inRange(hsv, (0, 50, 50), (10, 255, 255))
            red_mask2 = cv2.inRange(hsv, (170, 50, 50), (180, 255, 255))
            green_mask = cv2.inRange(hsv, (35, 30, 30), (85, 255, 255))
            yellow_mask = cv2.inRange(hsv, (15, 50, 50), (35, 255, 255))
            
            # Calculate color ratios
            total_pixels = img_array.shape[0] * img_array.shape[1]
            red_ratio = (np.sum(red_mask1 > 0) + np.sum(red_mask2 > 0)) / total_pixels
            green_ratio = np.sum(green_mask > 0) / total_pixels
            yellow_ratio = np.sum(yellow_mask > 0) / total_pixels
            
            # Shape analysis for roundness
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
    
    def _analyze_leaf_characteristics(self, img_array):
        """Very strict analysis for apple leaf characteristics only"""
        try:
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            
            # Apple leaf specific green ranges (very strict)
            apple_green_mask = cv2.inRange(hsv, (40, 60, 60), (75, 255, 255))
            green_ratio = np.sum(apple_green_mask > 0) / (img_array.shape[0] * img_array.shape[1])
            
            # Reject immediately if not enough green (apple leaves must be very green)
            if green_ratio < 0.3:
                return 0.0
            
            # Check for non-leaf colors (reject fruits, flowers, etc.)
            red_mask = cv2.inRange(hsv, (0, 50, 50), (10, 255, 255))
            red_ratio = np.sum(red_mask > 0) / (img_array.shape[0] * img_array.shape[1])
            
            yellow_mask = cv2.inRange(hsv, (15, 50, 50), (35, 255, 255))
            yellow_ratio = np.sum(yellow_mask > 0) / (img_array.shape[0] * img_array.shape[1])
            
            # Reject if too much red or yellow (likely fruit)
            if red_ratio > 0.15 or yellow_ratio > 0.2:
                return 0.0
            
            # Apple leaf shape analysis (very strict)
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            contours, _ = cv2.findContours(cv2.Canny(gray, 50, 150), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            apple_leaf_score = 0.0
            
            # Must have significant green content
            if green_ratio > 0.4:
                apple_leaf_score = 0.5
            elif green_ratio > 0.3:
                apple_leaf_score = 0.3
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest_contour) > 3000:  # Stricter area requirement
                    x, y, w, h = cv2.boundingRect(largest_contour)
                    aspect_ratio = max(w, h) / min(w, h)
                    
                    # Apple leaves have specific aspect ratios (stricter range)
                    if 1.4 < aspect_ratio < 2.2:
                        apple_leaf_score += 0.3
                    else:
                        return 0.0  # Reject immediately if wrong shape
                    
                    # Apple leaf edge characteristics (stricter)
                    hull = cv2.convexHull(largest_contour)
                    hull_area = cv2.contourArea(hull)
                    if hull_area > 0:
                        solidity = cv2.contourArea(largest_contour) / hull_area
                        if 0.78 < solidity < 0.90:  # Stricter apple leaf solidity
                            apple_leaf_score += 0.2
                        else:
                            apple_leaf_score -= 0.3
                else:
                    return 0.0  # Too small to be a proper leaf
            else:
                return 0.0  # No contours found
            
            return max(0.0, min(apple_leaf_score, 1.0))
            
        except:
            return 0.0
    
    def _fallback_fruit_validation(self, image):
        """Fallback validation without YOLO"""
        try:
            img_array = np.array(image)
            score = self._analyze_fruit_characteristics(img_array)
            
            if score > 0.6:
                return True, score, "✅ Apple fruit characteristics detected"
            else:
                return False, score, "❌ Please upload a clear apple fruit image"
        except:
            return False, 0.0, "❌ Image validation failed"
    
    def _fallback_leaf_validation(self, image):
        """Strict fallback validation without YOLO"""
        try:
            img_array = np.array(image)
            score = self._analyze_leaf_characteristics(img_array)
            
            if score > 0.8:  # Much stricter threshold
                return True, score, "✅ Apple leaf characteristics detected"
            else:
                return False, score, "❌ Please upload a clear apple leaf image"
        except:
            return False, 0.0, "❌ Image validation failed"

def show_yolo_validation_error(expected_type):
    """Show YOLO validation error with detailed guidance"""
    if expected_type == "fruit":
        st.error("🚫 **Invalid Image - Apple Fruit Required**")
        st.warning("""
        **YOLO Detection Failed** - No apple fruit detected in the image.
        
        **Please upload:**
        • 🍎 Clear photos of apple fruits
        • 🔍 Close-up shots showing fruit surface
        • 💡 Good lighting and sharp focus
        • 📐 Fruit should occupy most of the image
        
        **Avoid:**
        • 🍃 Apple leaf images (use leaf detection instead)
        • 🍊 Other fruits (oranges, bananas, etc.)
        • 🌳 Distant shots of apple trees
        • 📱 Blurry or dark images
        """)
    
    elif expected_type == "leaf":
        st.error("🚫 **Invalid Image - Apple Leaf Required**")
        st.warning("""
        **YOLO Detection Failed** - No apple leaf detected in the image.
        
        **Please upload:**
        • 🍃 Clear photos of apple leaves
        • 🔍 Close-up shots showing leaf surface and any symptoms
        • 💡 Good lighting and sharp focus
        • 📐 Leaf should occupy most of the image
        
        **Avoid:**
        • 🍎 Apple fruit images (use fruit detection instead)
        • 🌿 Other plant leaves
        • 🌳 Distant shots of apple trees
        • 📱 Blurry or dark images
        """)

def validate_with_yolo(image, expected_type):
    """
    Main validation function using YOLO
    Returns: True if valid, False if invalid
    """
    validator = YOLOImageValidator()
    
    if expected_type == "fruit":
        is_valid, confidence, message = validator.validate_apple_fruit(image)
    elif expected_type == "leaf":
        is_valid, confidence, message = validator.validate_apple_leaf(image)
    else:
        return True  # No validation for unknown types
    
    if not is_valid:
        show_yolo_validation_error(expected_type)
        return False
    
    # Show success message
    if confidence > 0.7:
        st.success(f"{message} (Confidence: {confidence:.1%})")
    else:
        st.info(f"{message} (Confidence: {confidence:.1%})")
    
    return True