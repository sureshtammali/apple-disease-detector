from transformers import AutoModelForImageClassification
from PIL import Image
import torch
import torchvision.transforms as transforms

class PlantDiseaseDetector:
    def __init__(self):
        self.model_name = "mesabo/agri-plant-disease-resnet50"
        self.model = AutoModelForImageClassification.from_pretrained(self.model_name)
        self.model.eval()

        # Standard ImageNet preprocessing (matches ResNet training)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

    def predict(self, image_path):
        image = Image.open(image_path).convert("RGB")
        tensor = self.transform(image).unsqueeze(0)

        with torch.no_grad():
            outputs = self.model(pixel_values=tensor)
            probs = torch.nn.functional.softmax(outputs.logits[0], dim=-1)

        predicted_class_id = probs.argmax().item()
        confidence = probs[predicted_class_id].item()
        predicted_label = self.model.config.id2label[predicted_class_id]

        return predicted_label, confidence

if __name__ == "__main__":
    detector = PlantDiseaseDetector()
    result = detector.predict("sample_image.jpg")
    print(f"Disease: {result[0]}, Confidence: {result[1]:.2%}")
