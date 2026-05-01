from disease_detector import PlantDiseaseDetector
import os
import json

def batch_predict(image_folder, output_file="results.json"):
    detector = PlantDiseaseDetector()
    results = {}
    
    for filename in os.listdir(image_folder):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_path = os.path.join(image_folder, filename)
            disease, confidence = detector.predict(image_path)
            results[filename] = {"disease": disease, "confidence": confidence}
            print(f"{filename}: {disease} ({confidence:.2%})")
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    return results

if __name__ == "__main__":
    batch_predict("images")