import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import numpy as np
import cv2

class GradCAMDetector:
    def __init__(self):
        self.model_name = "mesabo/agri-plant-disease-resnet50"
        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        self.model = AutoModelForImageClassification.from_pretrained(self.model_name)
        
    def generate_gradcam(self, image_path):
        image = Image.open(image_path).convert("RGB")
        original_size = image.size
        inputs = self.processor(image, return_tensors="pt")
        inputs.requires_grad_(True)
        
        # Forward pass
        outputs = self.model(**inputs)
        predictions = F.softmax(outputs.logits[0], dim=-1)
        predicted_class = predictions.argmax().item()
        
        # Backward pass
        self.model.zero_grad()
        outputs.logits[0, predicted_class].backward()
        
        # Get gradients from input
        gradients = inputs.grad.squeeze()
        
        # Create attention map from gradients
        attention = torch.mean(torch.abs(gradients), dim=0)
        attention = (attention - attention.min()) / (attention.max() - attention.min() + 1e-8)
        
        # Resize to original image size
        attention_np = attention.detach().numpy()
        heatmap = cv2.resize(attention_np, original_size)
        
        return heatmap, self.model.config.id2label[predicted_class], predictions[predicted_class].item()
    
    def overlay_heatmap(self, image_path, heatmap, alpha=0.4):
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Normalize heatmap
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Overlay
        overlayed = cv2.addWeighted(image, 1-alpha, heatmap, alpha, 0)
        return overlayed