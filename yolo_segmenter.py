from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

class YOLOSegmenter:
    def __init__(self):
        self.model = YOLO('yolov8n-seg.pt')
    
    def segment_leaf(self, image_path):
        results = self.model(image_path)
        
        for result in results:
            if result.masks is not None:
                # Get the largest mask (assume it's the main plant)
                masks = result.masks.data.cpu().numpy()
                largest_mask = masks[0] if len(masks) > 0 else None
                
                if largest_mask is not None:
                    return self.apply_mask(image_path, largest_mask)
        
        # Return original if no segmentation
        return Image.open(image_path)
    
    def apply_mask(self, image_path, mask):
        image = cv2.imread(image_path)
        h, w = image.shape[:2]
        
        # Resize mask to image size
        mask_resized = cv2.resize(mask, (w, h))
        
        # Apply mask
        masked = image * mask_resized[:, :, np.newaxis]
        
        return Image.fromarray(cv2.cvtColor(masked.astype(np.uint8), cv2.COLOR_BGR2RGB))