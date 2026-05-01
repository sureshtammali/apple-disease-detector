import cv2
import numpy as np
from PIL import Image

class ImagePreprocessor:
    def enhance_image(self, image_path):
        # Load image
        image = cv2.imread(image_path)
        
        # Enhance contrast and brightness
        alpha = 1.2  # Contrast
        beta = 10    # Brightness
        enhanced = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        
        # Reduce noise
        denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
        
        # Sharpen image
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(denoised, -1, kernel)
        
        # Convert back to PIL
        return Image.fromarray(cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB))
    
    def crop_center_leaf(self, image_path):
        image = cv2.imread(image_path)
        h, w = image.shape[:2]
        
        # Crop center 80% to focus on main leaf
        crop_size = int(min(h, w) * 0.8)
        start_x = (w - crop_size) // 2
        start_y = (h - crop_size) // 2
        
        cropped = image[start_y:start_y+crop_size, start_x:start_x+crop_size]
        
        return Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))