import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import timm
import cv2
import numpy as np
from PIL import Image
import json
import os
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

class AdvancedAppleDiseaseModel:
    def __init__(self, model_path='best_fast_cpu_model.pth', data_dir='C:/Users/ASUS/Desktop/Disease/Dataset/Apple_Fruit_Diseases'):
        self.model_path = model_path
        self.data_dir = data_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Disease classes
        self.classes = ['Apple_Black_rot', 'Apple_healthy', 'Apple_rust', 'Apple_scab']
        
        # Disease information database
        self.disease_info = {
            'Apple_Black_rot': {
                'severity': 'High',
                'symptoms': 'Dark, circular spots on fruit with concentric rings',
                'treatment': 'Remove infected fruits, apply fungicide, improve air circulation',
                'prevention': 'Prune for air circulation, avoid overhead watering',
                'economic_impact': 'High - can cause 50-80% fruit loss'
            },
            'Apple_healthy': {
                'severity': 'None',
                'symptoms': 'No visible disease symptoms',
                'treatment': 'Continue regular care and monitoring',
                'prevention': 'Maintain good orchard hygiene and regular inspection',
                'economic_impact': 'None - healthy fruit'
            },
            'Apple_rust': {
                'severity': 'Medium',
                'symptoms': 'Orange-yellow spots on leaves and fruit',
                'treatment': 'Apply fungicide, remove alternate hosts',
                'prevention': 'Plant resistant varieties, manage alternate hosts',
                'economic_impact': 'Medium - reduces fruit quality and yield'
            },
            'Apple_scab': {
                'severity': 'High',
                'symptoms': 'Dark, scaly lesions on fruit and leaves',
                'treatment': 'Fungicide application, sanitation practices',
                'prevention': 'Choose resistant varieties, proper spacing',
                'economic_impact': 'High - major commercial apple disease'
            }
        }
        
        # Load model
        self.model = self._load_model()
        
        # Transform for inference
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def _create_model_architecture(self):
        """Create the same model architecture as training"""
        model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=len(self.classes))
        
        # Enhanced classifier (same as training)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, len(self.classes))
        )
        return model
    
    def _load_model(self):
        """Load the trained model"""
        model = self._create_model_architecture()
        
        if os.path.exists(self.model_path):
            model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            print(f"✅ Model loaded from {self.model_path}")
        else:
            print(f"❌ Model file not found: {self.model_path}")
            return None
            
        model.to(self.device)
        model.eval()
        return model
    
    def preprocess_image(self, image_path):
        """Advanced image preprocessing"""
        # Load image
        image = Image.open(image_path).convert('RGB')
        original_image = np.array(image)
        
        # Apply transforms
        tensor_image = self.transform(image).unsqueeze(0).to(self.device)
        
        return tensor_image, original_image
    
    def extract_features(self, image_tensor):
        """Extract deep features from the model"""
        features = {}
        
        def hook_fn(name):
            def hook(module, input, output):
                features[name] = output.detach()
            return hook
        
        # Register hooks for feature extraction
        hooks = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.AdaptiveAvgPool2d):
                hooks.append(module.register_forward_hook(hook_fn(name)))
        
        # Forward pass
        with torch.no_grad():
            _ = self.model(image_tensor)
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        return features
    
    def predict_with_confidence(self, image_path):
        """Make prediction with confidence scores and additional analysis"""
        if self.model is None:
            return None
        
        # Preprocess image
        image_tensor, original_image = self.preprocess_image(image_path)
        
        # Extract features
        features = self.extract_features(image_tensor)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence_scores = probabilities.cpu().numpy()[0]
            predicted_class_idx = np.argmax(confidence_scores)
            predicted_class = self.classes[predicted_class_idx]
            max_confidence = confidence_scores[predicted_class_idx]
        
        # Analyze image quality
        image_quality = self._analyze_image_quality(original_image)
        
        # Generate comprehensive result
        result = {
            'timestamp': datetime.now().isoformat(),
            'image_path': image_path,
            'prediction': {
                'class': predicted_class,
                'confidence': float(max_confidence),
                'all_probabilities': {self.classes[i]: float(confidence_scores[i]) for i in range(len(self.classes))}
            },
            'disease_info': self.disease_info.get(predicted_class, {}),
            'image_analysis': image_quality,
            'recommendation': self._generate_recommendation(predicted_class, max_confidence, image_quality),
            'risk_assessment': self._assess_risk(predicted_class, max_confidence)
        }
        
        return result
    
    def _analyze_image_quality(self, image):
        """Analyze image quality metrics"""
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Calculate metrics
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        brightness = np.mean(gray)
        contrast = np.std(gray)
        
        # Determine quality
        quality_score = 0
        if blur_score > 100:
            quality_score += 25
        if 50 < brightness < 200:
            quality_score += 25
        if contrast > 30:
            quality_score += 25
        if image.shape[0] >= 224 and image.shape[1] >= 224:
            quality_score += 25
        
        return {
            'blur_score': float(blur_score),
            'brightness': float(brightness),
            'contrast': float(contrast),
            'resolution': f"{image.shape[1]}x{image.shape[0]}",
            'quality_score': quality_score,
            'quality_rating': 'Excellent' if quality_score >= 75 else 'Good' if quality_score >= 50 else 'Fair' if quality_score >= 25 else 'Poor'
        }
    
    def _generate_recommendation(self, predicted_class, confidence, image_quality):
        """Generate actionable recommendations"""
        recommendations = []
        
        # Confidence-based recommendations
        if confidence < 0.7:
            recommendations.append("⚠️ Low confidence prediction. Consider taking additional photos from different angles.")
        
        # Image quality recommendations
        if image_quality['quality_score'] < 50:
            recommendations.append("📸 Image quality could be improved for better accuracy.")
        
        # Disease-specific recommendations
        if predicted_class != 'Apple_healthy':
            disease_info = self.disease_info.get(predicted_class, {})
            recommendations.append(f"🔬 Disease detected: {predicted_class}")
            recommendations.append(f"💊 Treatment: {disease_info.get('treatment', 'Consult agricultural expert')}")
            recommendations.append(f"🛡️ Prevention: {disease_info.get('prevention', 'Follow good agricultural practices')}")
        else:
            recommendations.append("✅ Fruit appears healthy. Continue regular monitoring.")
        
        return recommendations
    
    def _assess_risk(self, predicted_class, confidence):
        """Assess economic and agricultural risk"""
        if predicted_class == 'Apple_healthy':
            return {
                'level': 'Low',
                'economic_impact': 'None',
                'action_urgency': 'Routine monitoring'
            }
        
        disease_info = self.disease_info.get(predicted_class, {})
        severity = disease_info.get('severity', 'Unknown')
        
        risk_level = 'High' if severity == 'High' and confidence > 0.8 else 'Medium' if severity in ['High', 'Medium'] else 'Low'
        
        return {
            'level': risk_level,
            'economic_impact': disease_info.get('economic_impact', 'Unknown'),
            'action_urgency': 'Immediate' if risk_level == 'High' else 'Within 1-2 days' if risk_level == 'Medium' else 'Monitor closely'
        }
    
    def batch_predict(self, image_folder):
        """Predict multiple images in a folder"""
        results = []
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        for filename in os.listdir(image_folder):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                image_path = os.path.join(image_folder, filename)
                result = self.predict_with_confidence(image_path)
                if result:
                    results.append(result)
        
        return results
    
    def generate_report(self, results, output_path='disease_detection_report.json'):
        """Generate comprehensive analysis report"""
        if not results:
            return
        
        # Summary statistics
        total_images = len(results)
        disease_counts = {}
        confidence_scores = []
        
        for result in results:
            pred_class = result['prediction']['class']
            confidence = result['prediction']['confidence']
            
            disease_counts[pred_class] = disease_counts.get(pred_class, 0) + 1
            confidence_scores.append(confidence)
        
        # Generate report
        report = {
            'analysis_summary': {
                'total_images_analyzed': total_images,
                'analysis_date': datetime.now().isoformat(),
                'average_confidence': float(np.mean(confidence_scores)),
                'disease_distribution': disease_counts
            },
            'detailed_results': results,
            'recommendations': self._generate_batch_recommendations(disease_counts, confidence_scores)
        }
        
        # Save report
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"📊 Report saved to {output_path}")
        return report
    
    def _generate_batch_recommendations(self, disease_counts, confidence_scores):
        """Generate recommendations for batch analysis"""
        recommendations = []
        
        total_images = sum(disease_counts.values())
        healthy_count = disease_counts.get('Apple_healthy', 0)
        diseased_count = total_images - healthy_count
        
        if diseased_count > 0:
            disease_percentage = (diseased_count / total_images) * 100
            recommendations.append(f"🚨 {disease_percentage:.1f}% of analyzed fruits show disease symptoms")
            
            if disease_percentage > 20:
                recommendations.append("⚠️ High disease incidence detected. Immediate action recommended.")
            
            # Specific disease recommendations
            for disease, count in disease_counts.items():
                if disease != 'Apple_healthy' and count > 0:
                    percentage = (count / total_images) * 100
                    recommendations.append(f"• {disease}: {count} cases ({percentage:.1f}%)")
        
        avg_confidence = np.mean(confidence_scores)
        if avg_confidence < 0.7:
            recommendations.append("📸 Consider improving image quality for more accurate predictions")
        
        return recommendations
    
    def visualize_predictions(self, results, save_path='prediction_visualization.png'):
        """Create visualization of prediction results"""
        if not results:
            return
        
        # Extract data for visualization
        classes = [r['prediction']['class'] for r in results]
        confidences = [r['prediction']['confidence'] for r in results]
        
        # Create subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Disease distribution
        disease_counts = {cls: classes.count(cls) for cls in set(classes)}
        ax1.pie(disease_counts.values(), labels=disease_counts.keys(), autopct='%1.1f%%')
        ax1.set_title('Disease Distribution')
        
        # Confidence distribution
        ax2.hist(confidences, bins=20, alpha=0.7, color='skyblue')
        ax2.set_xlabel('Confidence Score')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Confidence Score Distribution')
        
        # Confidence by class
        class_conf = {}
        for cls in set(classes):
            class_conf[cls] = [confidences[i] for i, c in enumerate(classes) if c == cls]
        
        ax3.boxplot(class_conf.values(), labels=class_conf.keys())
        ax3.set_ylabel('Confidence Score')
        ax3.set_title('Confidence by Disease Class')
        ax3.tick_params(axis='x', rotation=45)
        
        # Risk assessment
        risk_levels = [r['risk_assessment']['level'] for r in results]
        risk_counts = {level: risk_levels.count(level) for level in set(risk_levels)}
        colors = {'Low': 'green', 'Medium': 'orange', 'High': 'red'}
        ax4.bar(risk_counts.keys(), risk_counts.values(), 
                color=[colors.get(k, 'gray') for k in risk_counts.keys()])
        ax4.set_ylabel('Number of Cases')
        ax4.set_title('Risk Level Distribution')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"📈 Visualization saved to {save_path}")

def main():
    """Example usage of the advanced model"""
    # Initialize the model
    model = AdvancedAppleDiseaseModel()
    
    # Example single prediction
    # result = model.predict_with_confidence('path/to/your/apple/image.jpg')
    # print(json.dumps(result, indent=2))
    
    # Example batch prediction
    # results = model.batch_predict('path/to/image/folder')
    # model.generate_report(results)
    # model.visualize_predictions(results)
    
    print("🍎 Advanced Apple Disease Detection Model Ready!")
    print("Features:")
    print("✅ High-accuracy disease classification")
    print("✅ Confidence scoring and uncertainty quantification")
    print("✅ Image quality analysis")
    print("✅ Comprehensive disease information database")
    print("✅ Risk assessment and economic impact analysis")
    print("✅ Actionable treatment recommendations")
    print("✅ Batch processing capabilities")
    print("✅ Detailed reporting and visualization")

if __name__ == "__main__":
    main()