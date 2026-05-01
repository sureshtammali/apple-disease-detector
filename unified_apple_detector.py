from apple_fruit_detector import AppleFruitDiseaseDetector
from apple_leaf_detector import AppleLeafDiseaseDetector
from datetime import datetime
import os

class UnifiedAppleDetector:
    def __init__(self):
        self.fruit_detector = AppleFruitDiseaseDetector()
        self.leaf_detector = AppleLeafDiseaseDetector()
        
        # Detection type mapping
        self.detection_types = {
            'fruit': self.fruit_detector,
            'leaf': self.leaf_detector,
            'auto': 'auto_detect'
        }
    
    def detect_image_type(self, image_path):
        """
        Simple heuristic to determine if image is fruit or leaf
        In production, you might want a more sophisticated classifier
        """
        # For now, return 'fruit' as default
        # You can enhance this with image analysis
        return 'fruit'
    
    def predict(self, image_path, detection_type='auto'):
        """
        Unified prediction method
        
        Args:
            image_path: Path to image or PIL Image
            detection_type: 'fruit', 'leaf', or 'auto'
        """
        results = {
            'timestamp': datetime.now().isoformat(),
            'detection_type': detection_type
        }
        
        try:
            # Auto-detect type if requested
            if detection_type == 'auto':
                detection_type = self.detect_image_type(image_path)
                results['auto_detected_type'] = detection_type
            
            # Select appropriate detector
            if detection_type == 'fruit':
                detector = self.fruit_detector
                results['detector_used'] = 'Apple Fruit Disease Detector'
            elif detection_type == 'leaf':
                detector = self.leaf_detector
                results['detector_used'] = 'Apple Leaf Disease Detector'
            else:
                return {'error': f'Invalid detection type: {detection_type}'}
            
            # Perform prediction
            disease, confidence, probabilities = detector.predict(image_path)
            
            if disease == "Error":
                return {'error': 'Prediction failed', 'details': results}
            
            # Get disease information
            disease_info = detector.get_disease_info(disease)
            
            # Compile results
            results.update({
                'disease': disease,
                'confidence': confidence,
                'all_probabilities': probabilities,
                'disease_info': disease_info,
                'success': True
            })
            
            return results
            
        except Exception as e:
            results.update({
                'error': str(e),
                'success': False
            })
            return results
    
    def predict_both(self, image_path):
        """
        Run both fruit and leaf detection on the same image
        """
        fruit_result = self.predict(image_path, 'fruit')
        leaf_result = self.predict(image_path, 'leaf')
        
        return {
            'timestamp': datetime.now().isoformat(),
            'fruit_analysis': fruit_result,
            'leaf_analysis': leaf_result,
            'combined_analysis': self._combine_results(fruit_result, leaf_result)
        }
    
    def _combine_results(self, fruit_result, leaf_result):
        """
        Combine fruit and leaf results for comprehensive analysis
        """
        if not (fruit_result.get('success') and leaf_result.get('success')):
            return {'error': 'One or both analyses failed'}
        
        # Determine primary diagnosis based on higher confidence
        fruit_conf = fruit_result.get('confidence', 0)
        leaf_conf = leaf_result.get('confidence', 0)
        
        if fruit_conf > leaf_conf:
            primary = {
                'type': 'fruit',
                'disease': fruit_result['disease'],
                'confidence': fruit_conf,
                'info': fruit_result['disease_info']
            }
            secondary = {
                'type': 'leaf',
                'disease': leaf_result['disease'],
                'confidence': leaf_conf,
                'info': leaf_result['disease_info']
            }
        else:
            primary = {
                'type': 'leaf',
                'disease': leaf_result['disease'],
                'confidence': leaf_conf,
                'info': leaf_result['disease_info']
            }
            secondary = {
                'type': 'fruit',
                'disease': fruit_result['disease'],
                'confidence': fruit_conf,
                'info': fruit_result['disease_info']
            }
        
        return {
            'primary_diagnosis': primary,
            'secondary_diagnosis': secondary,
            'recommendation': self._get_combined_recommendation(primary, secondary)
        }
    
    def _get_combined_recommendation(self, primary, secondary):
        """
        Generate combined treatment recommendation
        """
        if primary['disease'].endswith('healthy') and secondary['disease'].endswith('healthy'):
            return "Both fruit and leaves appear healthy. Continue regular monitoring."
        
        recommendations = []
        
        if not primary['disease'].endswith('healthy'):
            recommendations.append(f"Primary concern ({primary['type']}): {primary['info']['treatment']}")
        
        if not secondary['disease'].endswith('healthy'):
            recommendations.append(f"Secondary concern ({secondary['type']}): {secondary['info']['treatment']}")
        
        return " | ".join(recommendations) if recommendations else "Continue monitoring."
    
    def get_model_status(self):
        """
        Check status of both models
        """
        return {
            'fruit_detector': {
                'loaded': self.fruit_detector.model is not None,
                'classes': self.fruit_detector.classes,
                'model_path': self.fruit_detector.model_path
            },
            'leaf_detector': {
                'loaded': self.leaf_detector.model is not None,
                'classes': self.leaf_detector.classes,
                'model_path': self.leaf_detector.model_path
            }
        }