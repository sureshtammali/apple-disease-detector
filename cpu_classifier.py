import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import timm
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os

class CPUOptimizedClassifier:
    def __init__(self, data_dir, num_classes=6):
        self.data_dir = data_dir
        self.num_classes = num_classes
        self.device = torch.device('cpu')
        
        self.class_names = ['Anthracnose', 'Black Pox', 'Black Rot', 'Codling Moth', 'Healthy', 'Powdery Mildew']
        
        # Optimized transforms for 224x224
        self.train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.1)
        ])
        
        self.val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def create_model(self, model_name='efficientnet_b0'):
        model = timm.create_model(model_name, pretrained=True, num_classes=self.num_classes)
        
        # Add dropout for regularization
        if hasattr(model, 'classifier'):
            in_features = model.classifier.in_features
            model.classifier = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(in_features, 256),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(256, self.num_classes)
            )
        
        return model
    
    def load_data(self, batch_size=32):
        train_dataset = ImageFolder(os.path.join(self.data_dir, 'train'), transform=self.train_transform)
        val_dataset = ImageFolder(os.path.join(self.data_dir, 'validation'), transform=self.val_transform)
        test_dataset = ImageFolder(os.path.join(self.data_dir, 'test'), transform=self.val_transform)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
        
        return train_loader, val_loader, test_loader
    
    def train_model(self, model, train_loader, val_loader, epochs=40):
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        best_val_acc = 0.0
        
        for epoch in range(epochs):
            # Training
            model.train()
            train_correct = 0
            train_total = 0
            
            pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
            for data, target in pbar:
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                _, predicted = torch.max(output.data, 1)
                train_total += target.size(0)
                train_correct += (predicted == target).sum().item()
                
                pbar.set_postfix({'Acc': f'{100.*train_correct/train_total:.1f}%'})
            
            # Validation
            model.eval()
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for data, target in val_loader:
                    output = model(data)
                    _, predicted = torch.max(output.data, 1)
                    val_total += target.size(0)
                    val_correct += (predicted == target).sum().item()
            
            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total
            
            print(f'Epoch {epoch+1}: Train: {train_acc:.2f}%, Val: {val_acc:.2f}%')
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), f'best_{model.__class__.__name__.lower()}_model.pth')
            
            scheduler.step()
            
            if val_acc >= 95.0:
                print(f"Target accuracy achieved: {val_acc:.2f}%")
                break
        
        return best_val_acc
    
    def test_model(self, model, test_loader):
        model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc='Testing'):
                output = model(data)
                _, predicted = torch.max(output.data, 1)
                predictions.extend(predicted.numpy())
                targets.extend(target.numpy())
        
        accuracy = 100. * np.sum(np.array(predictions) == np.array(targets)) / len(targets)
        return accuracy, predictions, targets

class EnsembleCPUClassifier:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.models = ['efficientnet_b0', 'mobilenetv3_large_100']
        self.classifier = CPUOptimizedClassifier(data_dir)
    
    def train_ensemble(self):
        train_loader, val_loader, test_loader = self.classifier.load_data()
        trained_models = []
        accuracies = []
        
        for model_name in self.models:
            print(f"\nTraining {model_name}...")
            model = self.classifier.create_model(model_name)
            acc = self.classifier.train_model(model, train_loader, val_loader)
            trained_models.append((model, model_name))
            accuracies.append(acc)
            print(f"{model_name} best accuracy: {acc:.2f}%")
        
        return trained_models, test_loader, accuracies
    
    def predict_ensemble(self, models, test_loader):
        all_predictions = []
        
        for model, model_name in models:
            model.load_state_dict(torch.load(f'best_{model_name}_model.pth'))
            model.eval()
            
            predictions = []
            with torch.no_grad():
                for data, target in test_loader:
                    output = model(data)
                    probabilities = torch.softmax(output, dim=1)
                    predictions.append(probabilities.numpy())
            
            all_predictions.append(np.vstack(predictions))
        
        # Average predictions
        ensemble_probs = np.mean(all_predictions, axis=0)
        ensemble_preds = np.argmax(ensemble_probs, axis=1)
        
        # Get true labels
        targets = []
        for _, target in test_loader:
            targets.extend(target.numpy())
        
        accuracy = 100. * np.sum(ensemble_preds == np.array(targets)) / len(targets)
        return accuracy, ensemble_preds, targets

def main():
    data_dir = r'C:\Users\ASUS\Desktop\Disease\Dataset\Apple_Fruit_Diseases'
    
    print("CPU-Optimized Apple Disease Classification")
    print("Models: EfficientNet-B0 + MobileNetV3-Large")
    print("=" * 50)
    
    ensemble = EnsembleCPUClassifier(data_dir)
    
    # Train ensemble
    models, test_loader, individual_accs = ensemble.train_ensemble()
    
    print(f"\nIndividual accuracies:")
    for model_name, acc in zip(ensemble.models, individual_accs):
        print(f"{model_name}: {acc:.2f}%")
    
    # Test ensemble
    ensemble_acc, predictions, targets = ensemble.predict_ensemble(models, test_loader)
    print(f"\nEnsemble Test Accuracy: {ensemble_acc:.2f}%")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(targets, predictions, target_names=ensemble.classifier.class_names))
    
    # Confusion matrix
    cm = confusion_matrix(targets, predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
               xticklabels=ensemble.classifier.class_names, 
               yticklabels=ensemble.classifier.class_names)
    plt.title(f'Confusion Matrix - Accuracy: {ensemble_acc:.2f}%')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('cpu_ensemble_results.png', dpi=300)
    plt.show()
    
    if ensemble_acc >= 95.0:
        print("🎉 SUCCESS: Achieved 95%+ accuracy on CPU!")
    else:
        print(f"Achieved {ensemble_acc:.2f}% accuracy. Close to target!")

if __name__ == "__main__":
    main()