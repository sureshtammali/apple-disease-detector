import torch
import torch.nn as nn
import timm
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import numpy as np
from tqdm import tqdm
import os

class EnsembleAppleClassifier:
    def __init__(self, data_dir, num_classes=6):
        self.data_dir = data_dir
        self.num_classes = num_classes
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Multiple model architectures for ensemble
        self.model_configs = [
            {'name': 'efficientnet_b4', 'input_size': 384},
            {'name': 'convnext_base', 'input_size': 384},
            {'name': 'swin_base_patch4_window7_224', 'input_size': 224},
            {'name': 'vit_base_patch16_224', 'input_size': 224}
        ]
        
    def create_model(self, model_name, input_size):
        model = timm.create_model(model_name, pretrained=True, num_classes=self.num_classes)
        
        # Add advanced classifier head
        if hasattr(model, 'head'):
            in_features = model.head.in_features
            model.head = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(512, self.num_classes)
            )
        elif hasattr(model, 'classifier'):
            in_features = model.classifier.in_features
            model.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(512, self.num_classes)
            )
        
        return model.to(self.device)
    
    def get_transforms(self, input_size, is_training=False):
        if is_training:
            return transforms.Compose([
                transforms.Resize((input_size, input_size)),
                transforms.RandomRotation(30),
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomVerticalFlip(0.3),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
                transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.8, 1.2)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.2)
            ])
        else:
            return transforms.Compose([
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
    
    def train_single_model(self, model_config, epochs=30):
        print(f"Training {model_config['name']}...")
        
        # Create model
        model = self.create_model(model_config['name'], model_config['input_size'])
        
        # Load data with appropriate transforms
        train_transform = self.get_transforms(model_config['input_size'], is_training=True)
        val_transform = self.get_transforms(model_config['input_size'], is_training=False)
        
        train_dataset = ImageFolder(os.path.join(self.data_dir, 'train'), transform=train_transform)
        val_dataset = ImageFolder(os.path.join(self.data_dir, 'validation'), transform=val_transform)
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4)
        
        # Training setup
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        best_val_acc = 0.0
        
        for epoch in range(epochs):
            # Training
            model.train()
            train_correct = 0
            train_total = 0
            
            for data, target in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}'):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                _, predicted = torch.max(output.data, 1)
                train_total += target.size(0)
                train_correct += (predicted == target).sum().item()
            
            # Validation
            model.eval()
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for data, target in val_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    output = model(data)
                    
                    _, predicted = torch.max(output.data, 1)
                    val_total += target.size(0)
                    val_correct += (predicted == target).sum().item()
            
            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total
            
            print(f'Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%')
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), f'best_{model_config["name"]}_model.pth')
            
            scheduler.step()
            
            if val_acc >= 95.0:
                print(f"Target accuracy achieved for {model_config['name']}!")
                break
        
        return model, best_val_acc
    
    def train_ensemble(self):
        models = []
        accuracies = []
        
        for config in self.model_configs:
            model, acc = self.train_single_model(config)
            models.append((model, config))
            accuracies.append(acc)
            print(f"{config['name']} best validation accuracy: {acc:.2f}%")
        
        return models, accuracies
    
    def predict_ensemble(self, models, test_loader):
        all_predictions = []
        all_targets = []
        
        # Get predictions from each model
        model_predictions = []
        
        for model, config in models:
            model.eval()
            predictions = []
            targets = []
            
            # Load best weights
            model.load_state_dict(torch.load(f'best_{config["name"]}_model.pth'))
            
            # Create test loader with appropriate input size
            test_transform = self.get_transforms(config['input_size'], is_training=False)
            test_dataset = ImageFolder(os.path.join(self.data_dir, 'test'), transform=test_transform)
            current_test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=4)
            
            with torch.no_grad():
                for data, target in tqdm(current_test_loader, desc=f'Testing {config["name"]}'):
                    data, target = data.to(self.device), target.to(self.device)
                    output = model(data)
                    probabilities = torch.softmax(output, dim=1)
                    
                    predictions.extend(probabilities.cpu().numpy())
                    if len(targets) == 0:  # Only collect targets once
                        targets.extend(target.cpu().numpy())
            
            model_predictions.append(np.array(predictions))
            if len(all_targets) == 0:
                all_targets = targets
        
        # Ensemble prediction (average probabilities)
        ensemble_probs = np.mean(model_predictions, axis=0)
        ensemble_predictions = np.argmax(ensemble_probs, axis=1)
        
        accuracy = 100. * np.sum(ensemble_predictions == np.array(all_targets)) / len(all_targets)
        
        return accuracy, ensemble_predictions, all_targets

def main():
    ensemble = EnsembleAppleClassifier(
        data_dir=r'C:\Users\ASUS\Desktop\Disease\Dataset\Apple_Fruit_Diseases'
    )
    
    print("Training ensemble models...")
    models, individual_accuracies = ensemble.train_ensemble()
    
    print("\nIndividual model accuracies:")
    for i, (config, acc) in enumerate(zip(ensemble.model_configs, individual_accuracies)):
        print(f"{config['name']}: {acc:.2f}%")
    
    print("\nTesting ensemble...")
    ensemble_acc, predictions, targets = ensemble.predict_ensemble(models, None)
    
    print(f"\nEnsemble Test Accuracy: {ensemble_acc:.2f}%")
    
    if ensemble_acc >= 95.0:
        print("🎉 SUCCESS: Ensemble achieved target accuracy of 95%+!")
    else:
        print("Consider adding more models to the ensemble or increasing training epochs.")

if __name__ == "__main__":
    main()