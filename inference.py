import torch
import torch.nn as nn
import timm
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os

class AppleDiseaseInference:
    def __init__(self, model_path, model_name='efficientnet_b4', num_classes=6):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        self.num_classes = num_classes
        
        # Class names for apple diseases
        self.class_names = [
            'Anthracnose', 'Black Pox', 'Black Rot', 
            'Codling Moth', 'Healthy', 'Powdery Mildew'
        ]
        
        # Load model
        self.model = self.load_model(model_path)
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # TTA transforms for higher accuracy
        self.tta_transforms = [
            transforms.Compose([
                transforms.Resize((384, 384)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.Resize((384, 384)),
                transforms.RandomHorizontalFlip(1.0),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.Resize((384, 384)),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        ]
    
    def load_model(self, model_path):
        # Create model architecture
        model = timm.create_model(self.model_name, pretrained=False, num_classes=self.num_classes)
        
        # Add the same classifier head as training
        if hasattr(model, 'classifier'):
            in_features = model.classifier.in_features
            model.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(512, self.num_classes)
            )
        
        # Load trained weights
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.to(self.device)
        model.eval()
        
        return model
    
    def predict_single(self, image_path):
        """Predict single image"""
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        predicted_class = self.class_names[predicted.item()]
        confidence_score = confidence.item() * 100
        
        return predicted_class, confidence_score, probabilities.cpu().numpy()[0]
    
    def predict_with_tta(self, image_path):
        """Predict with Test Time Augmentation for higher accuracy"""
        image = Image.open(image_path).convert('RGB')
        predictions = []
        
        with torch.no_grad():
            for transform in self.tta_transforms:
                input_tensor = transform(image).unsqueeze(0).to(self.device)
                output = self.model(input_tensor)
                probabilities = torch.softmax(output, dim=1)
                predictions.append(probabilities.cpu().numpy()[0])
        
        # Average predictions
        avg_probabilities = np.mean(predictions, axis=0)
        predicted_idx = np.argmax(avg_probabilities)
        confidence_score = avg_probabilities[predicted_idx] * 100
        
        return self.class_names[predicted_idx], confidence_score, avg_probabilities
    
    def batch_predict(self, image_folder, use_tta=True):
        """Predict multiple images in a folder"""
        results = []
        
        for filename in os.listdir(image_folder):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(image_folder, filename)
                
                if use_tta:
                    predicted_class, confidence, probabilities = self.predict_with_tta(image_path)
                else:
                    predicted_class, confidence, probabilities = self.predict_single(image_path)
                
                results.append({
                    'filename': filename,
                    'predicted_class': predicted_class,
                    'confidence': confidence,
                    'probabilities': probabilities
                })
        
        return results

def main():
    # Check if model exists
    model_path = 'best_apple_disease_model.pth'
    if not os.path.exists(model_path):
        print("Model not found! Please train the model first using:")
        print("python apple_disease_classifier.py")
        return
    
    # Initialize inference
    predictor = AppleDiseaseInference(model_path)
    
    print("Apple Disease Classification - Inference")
    print("=" * 40)
    
    while True:
        choice = input("""
Choose option:
1. Predict single image
2. Predict batch of images
3. Exit

Enter choice (1-3): """)
        
        if choice == "1":
            image_path = input("Enter image path: ")
            if os.path.exists(image_path):
                predicted_class, confidence, probabilities = predictor.predict_with_tta(image_path)
                
                print(f"\nPrediction Results:")
                print(f"Predicted Class: {predicted_class}")
                print(f"Confidence: {confidence:.2f}%")
                print(f"\nAll Class Probabilities:")
                for i, class_name in enumerate(predictor.class_names):
                    print(f"{class_name}: {probabilities[i]*100:.2f}%")
            else:
                print("Image not found!")
        
        elif choice == "2":
            folder_path = input("Enter folder path: ")
            if os.path.exists(folder_path):
                results = predictor.batch_predict(folder_path, use_tta=True)
                
                print(f"\nBatch Prediction Results:")
                print("-" * 60)
                for result in results:
                    print(f"File: {result['filename']}")
                    print(f"Prediction: {result['predicted_class']} ({result['confidence']:.2f}%)")
                    print("-" * 60)
            else:
                print("Folder not found!")
        
        elif choice == "3":
            break
        
        else:
            print("Invalid choice!")

if __name__ == "__main__":
    main()