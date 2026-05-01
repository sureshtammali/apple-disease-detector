from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

class LeafSegmenter:
    def __init__(self):
        # Use YOLOv8 nano segmentation model
        self.model = YOLO('yolov8n-seg.pt')
    
    def segment_leaf(self, image_path):
        results = self.model(image_path)
        
        # Find plant/leaf objects (class 56 is potted plant in COCO)
        for result in results:
            if result.masks is not None:
                masks = result.masks.data.cpu().numpy()
                boxes = result.boxes.xyxy.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy()
                
                # Look for plant-related classes
                plant_classes = [56, 57, 58]  # potted plant, etc
                for i, cls in enumerate(classes):
                    if cls in plant_classes:
                        mask = masks[i]
                        return self.crop_roi(image_path, mask, boxes[i])
        
        # If no plant detected, return original
        return Image.open(image_path)
    
    def crop_roi(self, image_path, mask, box):
        image = cv2.imread(image_path)
        h, w = mask.shape
        
        # Resize mask to image size
        mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]))
        
        # Apply mask
        masked_image = image * mask_resized[:, :, np.newaxis]
        
        # Crop to bounding box
        x1, y1, x2, y2 = map(int, box)
        cropped = masked_image[y1:y2, x1:x2]
        
        return Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))