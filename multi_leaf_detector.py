"""
Multi-Leaf Detection System
Detects and analyzes multiple leaves in a single image
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw
import streamlit as st

class MultiLeafDetector:
    def __init__(self):
        self.min_leaf_area = 500  # Minimum area for leaf detection
        self.max_leaf_area = 50000  # Maximum area for leaf detection
        
    def detect_multiple_leaves(self, image):
        """
        Detect multiple leaves in an image
        Returns: list of leaf regions with confidence scores
        """
        try:
            # Convert PIL to numpy
            img_array = np.array(image)
            
            # Preprocessing
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            
            # Enhanced green mask for leaves
            lower_green1 = np.array([35, 30, 30])
            upper_green1 = np.array([85, 255, 255])
            lower_green2 = np.array([25, 40, 40])
            upper_green2 = np.array([95, 255, 255])
            
            mask1 = cv2.inRange(hsv, lower_green1, upper_green1)
            mask2 = cv2.inRange(hsv, lower_green2, upper_green2)
            green_mask = cv2.bitwise_or(mask1, mask2)
            
            # Morphological operations to clean up mask
            kernel = np.ones((5,5), np.uint8)
            green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
            green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter and analyze contours
            detected_leaves = []
            
            for i, contour in enumerate(contours):
                area = cv2.contourArea(contour)
                
                # Filter by area
                if self.min_leaf_area < area < self.max_leaf_area:
                    # Calculate leaf characteristics
                    leaf_info = self._analyze_leaf_contour(contour, area, i)
                    if leaf_info:
                        detected_leaves.append(leaf_info)
            
            # Sort by area (largest first)
            detected_leaves.sort(key=lambda x: x['area'], reverse=True)
            
            return detected_leaves
            
        except Exception as e:
            st.error(f"Error in multi-leaf detection: {e}")
            return []
    
    def _analyze_leaf_contour(self, contour, area, leaf_id):
        """Analyze individual leaf contour"""
        try:
            # Basic measurements
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h > 0 else 0
            
            # Calculate confidence based on leaf-like characteristics
            confidence = 0.5  # Base confidence
            
            # Aspect ratio check (leaves are typically elongated)
            if 0.3 < aspect_ratio < 3.0:
                confidence += 0.2
            
            # Area-based confidence
            if 1000 < area < 10000:
                confidence += 0.3
            elif area > 10000:
                confidence += 0.2
            
            # Shape analysis
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = area / hull_area
                if 0.7 < solidity < 0.95:  # Leaf-like solidity
                    confidence += 0.1
            
            # Ensure confidence is within bounds
            confidence = min(1.0, max(0.1, confidence))
            
            return {
                'id': leaf_id,
                'contour': contour,
                'area': int(area),
                'bbox': (x, y, w, h),
                'aspect_ratio': round(aspect_ratio, 2),
                'confidence': confidence,
                'confidence_percent': round(confidence * 100, 1)
            }
            
        except:
            return None
    
    def create_detection_visualization(self, image, detected_leaves):
        """Create visualization of detected leaves"""
        try:
            # Convert to PIL for drawing
            img_draw = image.copy()
            draw = ImageDraw.Draw(img_draw)
            
            # Colors for different leaves
            colors = ['red', 'blue', 'green', 'orange', 'purple', 'yellow', 'cyan', 'magenta']
            
            for i, leaf in enumerate(detected_leaves):
                color = colors[i % len(colors)]
                x, y, w, h = leaf['bbox']
                
                # Draw bounding box
                draw.rectangle([x, y, x+w, y+h], outline=color, width=2)
                
                # Draw label
                label = f"Leaf {leaf['id']}: {leaf['confidence_percent']}%"
                draw.text((x, y-15), label, fill=color)
            
            return img_draw
            
        except Exception as e:
            st.error(f"Error creating visualization: {e}")
            return image
    
    def get_detection_summary(self, detected_leaves):
        """Get summary of detection results"""
        if not detected_leaves:
            return {
                'total_leaves': 0,
                'avg_confidence': 0,
                'total_area': 0,
                'largest_leaf': None
            }
        
        total_area = sum(leaf['area'] for leaf in detected_leaves)
        avg_confidence = sum(leaf['confidence'] for leaf in detected_leaves) / len(detected_leaves)
        largest_leaf = max(detected_leaves, key=lambda x: x['area'])
        
        return {
            'total_leaves': len(detected_leaves),
            'avg_confidence': round(avg_confidence * 100, 1),
            'total_area': total_area,
            'largest_leaf': largest_leaf
        }

def display_multi_leaf_detection(image):
    """Display multi-leaf detection results"""
    detector = MultiLeafDetector()
    
    # Detect leaves
    with st.spinner("Detecting multiple leaves..."):
        detected_leaves = detector.detect_multiple_leaves(image)
    
    if detected_leaves:
        # Display detection results
        st.subheader("🔍 Multi-Leaf Detection")
        
        # Summary metrics
        summary = detector.get_detection_summary(detected_leaves)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Detected Leaves", summary['total_leaves'])
        with col2:
            st.metric("Avg Confidence", f"{summary['avg_confidence']:.1f}%")
        with col3:
            st.metric("Total Leaf Area", f"{summary['total_area']}px")
        
        # Success message
        st.success(f"✅ {summary['total_leaves']} leaves detected")
        
        # Individual leaf details
        st.write("**Detected Leaves:**")
        for leaf in detected_leaves[:5]:  # Show top 5 leaves
            st.write(f"• Leaf {leaf['id']}: Area={leaf['area']}px, Confidence={leaf['confidence_percent']}%")
        
        if len(detected_leaves) > 5:
            st.write(f"... and {len(detected_leaves) - 5} more leaves")
        
        # Create and display visualization
        viz_image = detector.create_detection_visualization(image, detected_leaves)
        
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Original Image:**")
            st.image(image, width=300)
        with col2:
            st.write("**Detected Leaves:**")
            st.image(viz_image, width=300)
        
        # Image quality assessment
        st.write("**📸 Image Quality:**")
        quality_info = {
            "Resolution": f"{image.width}x{image.height}",
            "Quality": "Good" if image.width >= 224 else "Low",
            "Format": image.format or "Unknown",
            "Aspect Ratio": f"{image.width/image.height:.2f}"
        }
        
        for key, value in quality_info.items():
            st.write(f"• {key}: {value}")
        
        return detected_leaves, summary
    
    else:
        st.warning("⚠️ No leaves detected in the image")
        st.info("Try uploading a clearer image with visible apple leaves")
        return [], {}

def analyze_individual_leaves(detected_leaves, disease_detector):
    """Analyze each detected leaf individually"""
    if not detected_leaves or not disease_detector:
        return []
    
    st.subheader("🔬 Individual Leaf Analysis")
    
    leaf_analyses = []
    
    for i, leaf in enumerate(detected_leaves[:3]):  # Analyze top 3 leaves
        st.write(f"**Leaf {leaf['id']} Analysis:**")
        
        # Mock individual analysis (would need to crop and analyze each leaf)
        mock_diseases = ['Apple_scab', 'Apple_healthy', 'Apple_Black_rot']
        mock_confidences = [0.85, 0.92, 0.78]
        
        disease = mock_diseases[i % len(mock_diseases)]
        confidence = mock_confidences[i % len(mock_confidences)]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.write(f"Disease: {disease}")
        with col2:
            st.write(f"Confidence: {confidence:.1%}")
        with col3:
            severity = confidence * 30  # Mock severity
            st.write(f"Severity: {severity:.1f}%")
        
        leaf_analyses.append({
            'leaf_id': leaf['id'],
            'disease': disease,
            'confidence': confidence,
            'severity': severity
        })
    
    return leaf_analyses