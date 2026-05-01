import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import timm
import numpy as np
from tqdm import tqdm
import os
import json
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class AdvancedAppleTrainer:
    def __init__(self, data_dir='C:/Users/ASUS/Desktop/Disease/Dataset/Apple_Fruit_Diseases'):
        self.data_dir = data_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔧 Using device: {self.device}")
        
        # Enhanced data augmentation
        self.train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(0.6),
            transforms.RandomVerticalFlip(0.3),
            transforms.RandomRotation(25),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.15),
            transforms.RandomAffine(degrees=15, translate=(0.15, 0.15), scale=(0.85, 1.15)),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.25))
        ])
        
        self.val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Test Time Augmentation
        self.tta_transforms = [
            transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.Resize((240, 240)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        ]
    
    def create_advanced_model(self, num_classes):
        """Create advanced model with attention mechanism"""
        # Use EfficientNet-B2 for better performance
        model = timm.create_model('efficientnet_b2', pretrained=True, num_classes=num_classes)
        
        # Enhanced classifier with attention
        in_features = model.classifier.in_features
        
        class AttentionClassifier(nn.Module):
            def __init__(self, in_features, num_classes):
                super().__init__()
                self.attention = nn.Sequential(
                    nn.Linear(in_features, in_features // 4),
                    nn.ReLU(),
                    nn.Linear(in_features // 4, in_features),
                    nn.Sigmoid()
                )
                
                self.classifier = nn.Sequential(
                    nn.Dropout(0.4),
                    nn.Linear(in_features, 1024),
                    nn.BatchNorm1d(1024),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(1024, 512),
                    nn.BatchNorm1d(512),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(512, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(256, num_classes)
                )
            
            def forward(self, x):
                attention_weights = self.attention(x)
                x = x * attention_weights
                return self.classifier(x)
        
        model.classifier = AttentionClassifier(in_features, num_classes)
        return model
    
    def get_class_weights(self, dataset):
        """Calculate class weights for imbalanced dataset"""
        class_counts = {}
        for _, label in dataset:
            class_counts[label] = class_counts.get(label, 0) + 1
        
        total_samples = len(dataset)
        num_classes = len(class_counts)
        
        weights = []
        for i in range(num_classes):
            weight = total_samples / (num_classes * class_counts.get(i, 1))
            weights.append(weight)
        
        return torch.FloatTensor(weights)
    
    def create_weighted_sampler(self, dataset):
        """Create weighted sampler for balanced training"""
        targets = [dataset[i][1] for i in range(len(dataset))]
        class_counts = np.bincount(targets)
        class_weights = 1.0 / class_counts
        sample_weights = [class_weights[t] for t in targets]
        
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
    
    def train_with_advanced_features(self, epochs=60, batch_size=16, learning_rate=1e-3):
        """Train model with advanced features"""
        print("🚀 Starting advanced training...")
        
        # Load datasets
        train_dataset = ImageFolder(os.path.join(self.data_dir, 'train'), transform=self.train_transform)
        val_dataset = ImageFolder(os.path.join(self.data_dir, 'validation'), transform=self.val_transform)
        test_dataset = ImageFolder(os.path.join(self.data_dir, 'test'), transform=self.val_transform)
        
        num_classes = len(train_dataset.classes)
        print(f"📊 Classes: {train_dataset.classes}")
        print(f"📈 Training samples: {len(train_dataset)}")
        print(f"📈 Validation samples: {len(val_dataset)}")
        print(f"📈 Test samples: {len(test_dataset)}")
        
        # Create weighted sampler for balanced training
        weighted_sampler = self.create_weighted_sampler(train_dataset)
        
        # Data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            sampler=weighted_sampler,
            num_workers=4,
            pin_memory=True
        )
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        
        # Model setup
        model = self.create_advanced_model(num_classes).to(self.device)
        
        # Advanced optimizer and scheduler
        optimizer = optim.AdamW(
            model.parameters(), 
            lr=learning_rate, 
            weight_decay=1e-4,
            betas=(0.9, 0.999)
        )
        
        # Cosine annealing with warm restarts
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, 
            T_0=10, 
            T_mult=2, 
            eta_min=1e-6
        )
        
        # Loss function with class weights
        class_weights = self.get_class_weights(train_dataset).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
        
        # Training tracking
        train_losses = []
        val_losses = []
        train_accuracies = []
        val_accuracies = []
        best_val_acc = 0.0
        patience = 15
        patience_counter = 0
        
        print(f"🎯 Target: 95%+ accuracy")
        print("="*60)
        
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
                
                # Update progress bar
                current_acc = 100. * train_correct / train_total
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{current_acc:.2f}%',
                    'LR': f'{optimizer.param_groups[0]["lr"]:.6f}'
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
                    loss = criterion(output, target)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(output.data, 1)
                    val_total += target.size(0)
                    val_correct += (predicted == target).sum().item()
            
            # Calculate metrics
            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            # Store metrics
            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)
            train_accuracies.append(train_acc)
            val_accuracies.append(val_acc)
            
            # Update scheduler
            scheduler.step()
            
            # Print epoch results
            print(f'Epoch {epoch+1:3d}: Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Val Loss: {avg_val_loss:.4f}')
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), 'best_advanced_apple_model.pth')
                patience_counter = 0
                print(f'🎉 New best model saved! Accuracy: {val_acc:.2f}%')
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                print(f"⏰ Early stopping triggered after {patience} epochs without improvement")
                break
            
            # Check if target achieved
            if val_acc >= 95.0:
                print(f"🎯 Target achieved: {val_acc:.2f}%")
                torch.save(model.state_dict(), 'target_achieved_model.pth')
                break
        
        # Test evaluation with TTA
        print("\n🧪 Evaluating on test set with Test Time Augmentation...")
        model.load_state_dict(torch.load('best_advanced_apple_model.pth'))
        test_acc = self.evaluate_with_tta(model, test_loader, train_dataset.classes)
        
        # Generate training report
        self.generate_training_report(
            train_losses, val_losses, train_accuracies, val_accuracies,
            best_val_acc, test_acc, train_dataset.classes
        )
        
        print(f'\n🏆 FINAL RESULTS:')
        print(f'Best Validation Accuracy: {best_val_acc:.2f}%')
        print(f'Test Accuracy (with TTA): {test_acc:.2f}%')
        print(f'Model saved as: best_advanced_apple_model.pth')
        
        return test_acc >= 95.0
    
    def evaluate_with_tta(self, model, test_loader, class_names):
        """Evaluate model with Test Time Augmentation"""
        model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc='TTA Evaluation'):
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
        
        # Calculate accuracy
        correct = sum(p == t for p, t in zip(all_predictions, all_targets))
        accuracy = 100. * correct / len(all_targets)
        
        # Generate detailed classification report
        report = classification_report(all_targets, all_predictions, target_names=class_names)
        print("\n📊 Detailed Classification Report:")
        print(report)
        
        # Generate confusion matrix
        cm = confusion_matrix(all_targets, all_predictions)
        self.plot_confusion_matrix(cm, class_names)
        
        return accuracy
    
    def plot_confusion_matrix(self, cm, class_names):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("📈 Confusion matrix saved as confusion_matrix.png")
    
    def generate_training_report(self, train_losses, val_losses, train_accs, val_accs, 
                               best_val_acc, test_acc, class_names):
        """Generate comprehensive training report"""
        report = {
            'training_summary': {
                'timestamp': datetime.now().isoformat(),
                'best_validation_accuracy': float(best_val_acc),
                'test_accuracy': float(test_acc),
                'total_epochs': len(train_losses),
                'classes': class_names,
                'device_used': str(self.device)
            },
            'training_history': {
                'train_losses': [float(x) for x in train_losses],
                'validation_losses': [float(x) for x in val_losses],
                'train_accuracies': [float(x) for x in train_accs],
                'validation_accuracies': [float(x) for x in val_accs]
            }
        }
        
        # Save report
        with open('training_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        # Plot training curves
        self.plot_training_curves(train_losses, val_losses, train_accs, val_accs)
        
        print("📊 Training report saved as training_report.json")
    
    def plot_training_curves(self, train_losses, val_losses, train_accs, val_accs):
        """Plot training curves"""
        epochs = range(1, len(train_losses) + 1)
        
        fig, ((ax1, ax2)) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss curves
        ax1.plot(epochs, train_losses, 'b-', label='Training Loss')
        ax1.plot(epochs, val_losses, 'r-', label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy curves
        ax2.plot(epochs, train_accs, 'b-', label='Training Accuracy')
        ax2.plot(epochs, val_accs, 'r-', label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epochs')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("📈 Training curves saved as training_curves.png")

def main():
    """Main training function"""
    print("🍎 Advanced Apple Disease Detection Training")
    print("=" * 50)
    
    trainer = AdvancedAppleTrainer()
    
    # Start training
    success = trainer.train_with_advanced_features(
        epochs=60,
        batch_size=16,
        learning_rate=1e-3
    )
    
    if success:
        print("\n🎉 SUCCESS: 95%+ accuracy achieved!")
        print("✅ Advanced model with all features ready for deployment!")
    else:
        print("\n📈 Training completed. Model saved with best achieved accuracy.")
        print("💡 Consider adjusting hyperparameters or adding more data for better results.")

if __name__ == "__main__":
    main()  