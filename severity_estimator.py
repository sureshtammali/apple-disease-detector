import cv2
import numpy as np
from PIL import Image

class SeverityEstimator:
    def __init__(self):
        pass
    
    def estimate_severity(self, image_path, disease_name):
        if "healthy" in disease_name.lower():
            return 0, "Healthy"
        
        image = cv2.imread(image_path)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Define color ranges for diseased areas
        disease_masks = self.get_disease_masks(hsv, disease_name)
        
        # Calculate total leaf area (green regions)
        green_lower = np.array([35, 40, 40])
        green_upper = np.array([85, 255, 255])
        leaf_mask = cv2.inRange(hsv, green_lower, green_upper)
        
        total_leaf_area = np.sum(leaf_mask > 0)
        infected_area = np.sum(disease_masks > 0)
        
        if total_leaf_area == 0:
            return 0, "Cannot determine"
        
        severity_percent = (infected_area / total_leaf_area) * 100
        severity_level = self.get_severity_level(severity_percent)
        
        return severity_percent, severity_level
    
    def get_disease_masks(self, hsv, disease_name):
        # Brown/yellow spots for most diseases
        if any(word in disease_name.lower() for word in ['spot', 'blight', 'rot']):
            lower = np.array([10, 50, 50])
            upper = np.array([30, 255, 255])
        # Rust diseases (orange/red)
        elif 'rust' in disease_name.lower():
            lower = np.array([0, 50, 50])
            upper = np.array([15, 255, 255])
        # Default to brown spots
        else:
            lower = np.array([10, 50, 50])
            upper = np.array([30, 255, 255])
        
        return cv2.inRange(hsv, lower, upper)
    
    def get_severity_level(self, percent):
        if percent < 5:
            return "Minimal"
        elif percent < 15:
            return "Mild"
        elif percent < 35:
            return "Moderate"
        elif percent < 60:
            return "Severe"
        else:
            return "Critical"