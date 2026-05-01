from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch
import numpy as np

class FeatureExtractor:
    def __init__(self):
        self.model_name = "mesabo/agri-plant-disease-resnet50"
        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        self.model = AutoModelForImageClassification.from_pretrained(self.model_name)
    
    def extract_features(self, image_path):
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(image, return_tensors="pt")
        
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            # Extract features from the last hidden layer before classification
            features = outputs.hidden_states[-1].squeeze().numpy()
        
        return features
    
    def predict_with_features(self, image_path):
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(image, return_tensors="pt")
        
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            predictions = torch.nn.functional.softmax(outputs.logits[0], dim=-1)
            features = outputs.hidden_states[-1].squeeze().numpy()
            
        predicted_class_id = predictions.argmax().item()
        confidence = predictions[predicted_class_id].item()
        predicted_label = self.model.config.id2label[predicted_class_id]
        
        return predicted_label, confidence, features

if __name__ == "__main__":
    extractor = FeatureExtractor()
    features = extractor.extract_features("sample_image.jpg")
    print(f"Feature vector shape: {features.shape}")
    print(f"Feature vector (first 10 values): {features[:10]}")