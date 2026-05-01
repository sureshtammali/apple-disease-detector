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
import warnings
warnings.filterwarnings('ignore')

class AppleDiseaseClassifier:
    def __init__(self, data_dir, model_name='efficientnet_b4', num_classes=6):
        self.data_dir = data_dir
        self.model_name = model_name
        self.num_classes = num_classes
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Advanced data augmentation for training
        self.train_transform = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.RandomRotation(30),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.3),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.8, 1.2)),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.33))
        ])
        
        # Test time augmentation transforms
        self.val_transform = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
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
        
    def create_model(self):
        # Use EfficientNet-B4 with advanced features
        model = timm.create_model(self.model_name, pretrained=True, num_classes=self.num_classes)
        
        # Add dropout for regularization
        if hasattr(model, 'classifier'):
            in_features = model.classifier.in_features
            model.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(512, self.num_classes)
            )
        
        return model.to(self.device)
    
    def load_data(self, batch_size=16):
        train_dataset = ImageFolder(os.path.join(self.data_dir, 'train'), transform=self.train_transform)
        val_dataset = ImageFolder(os.path.join(self.data_dir, 'validation'), transform=self.val_transform)
        test_dataset = ImageFolder(os.path.join(self.data_dir, 'test'), transform=self.val_transform)
        
        self.class_names = train_dataset.classes
        print(f"Classes: {self.class_names}")
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
        
        return train_loader, val_loader, test_loader
    
    def train_model(self, model, train_loader, val_loader, epochs=50):
        # Advanced optimizer and scheduler
        optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        best_val_acc = 0.0
        train_losses, val_losses, val_accuracies = [], [], []
        
        for epoch in range(epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
            for batch_idx, (data, target) in enumerate(pbar):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                train_total += target.size(0)
                train_correct += (predicted == target).sum().item()
                
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100.*train_correct/train_total:.2f}%'
                })
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for data, target in val_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    output = model(data)
                    val_loss += criterion(output, target).item()
                    
                    _, predicted = torch.max(output.data, 1)
                    val_total += target.size(0)
                    val_correct += (predicted == target).sum().item()
            
            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total
            
            train_losses.append(train_loss / len(train_loader))
            val_losses.append(val_loss / len(val_loader))
            val_accuracies.append(val_acc)
            
            print(f'Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%, LR: {scheduler.get_last_lr()[0]:.6f}')
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), 'best_apple_disease_model.pth')
                print(f'New best model saved with validation accuracy: {best_val_acc:.2f}%')
            
            scheduler.step()
            
            # Early stopping if accuracy > 95%
            if val_acc >= 95.0:
                print(f"Target accuracy achieved! Validation accuracy: {val_acc:.2f}%")
                break
        
        return train_losses, val_losses, val_accuracies, best_val_acc
    
    def test_with_tta(self, model, test_loader):
        model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc='Testing with TTA'):
                batch_predictions = []
                
                # Apply multiple TTA transforms
                for transform in self.tta_transforms:
                    tta_data = torch.stack([transform(transforms.ToPILImage()(img)) for img in data])
                    tta_data = tta_data.to(self.device)
                    output = model(tta_data)
                    batch_predictions.append(torch.softmax(output, dim=1))
                
                # Average predictions from all TTA transforms
                avg_prediction = torch.mean(torch.stack(batch_predictions), dim=0)
                _, predicted = torch.max(avg_prediction, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(target.numpy())
        
        accuracy = 100. * np.sum(np.array(all_predictions) == np.array(all_targets)) / len(all_targets)
        return accuracy, all_predictions, all_targets
    
    def plot_results(self, train_losses, val_losses, val_accuracies):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot losses
        ax1.plot(train_losses, label='Training Loss')
        ax1.plot(val_losses, label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Plot accuracy
        ax2.plot(val_accuracies, label='Validation Accuracy', color='green')
        ax2.axhline(y=95, color='red', linestyle='--', label='Target 95%')
        ax2.set_title('Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    # Initialize classifier
    classifier = AppleDiseaseClassifier(
        data_dir=r'C:\Users\ASUS\Desktop\Disease\Dataset\Apple_Fruit_Diseases',
        model_name='efficientnet_b4',
        num_classes=6
    )
    
    # Load data
    print("Loading data...")
    train_loader, val_loader, test_loader = classifier.load_data(batch_size=16)
    
    # Create model
    print("Creating model...")
    model = classifier.create_model()
    
    # Train model
    print("Starting training...")
    train_losses, val_losses, val_accuracies, best_val_acc = classifier.train_model(
        model, train_loader, val_loader, epochs=50
    )
    
    # Load best model for testing
    model.load_state_dict(torch.load('best_apple_disease_model.pth'))
    
    # Test with TTA
    print("Testing with Test Time Augmentation...")
    test_acc, predictions, targets = classifier.test_with_tta(model, test_loader)
    print(f"Final Test Accuracy with TTA: {test_acc:.2f}%")
    
    # Generate detailed report
    print("\nClassification Report:")
    print(classification_report(targets, predictions, target_names=classifier.class_names))
    
    # Plot results
    classifier.plot_results(train_losses, val_losses, val_accuracies)
    classifier.plot_confusion_matrix(targets, predictions)
    
    print(f"\nBest Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Final Test Accuracy: {test_acc:.2f}%")
    
    if test_acc >= 95.0:
        print("🎉 SUCCESS: Achieved target accuracy of 95%+!")
    else:
        print("Target accuracy not reached. Consider:")
        print("- Increasing training epochs")
        print("- Using ensemble methods")
        print("- Fine-tuning hyperparameters")

if __name__ == "__main__":
    main()