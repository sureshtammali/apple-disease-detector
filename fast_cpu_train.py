import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import timm
import numpy as np
from tqdm import tqdm
import os

class FastCPUClassifier:
    def __init__(self, data_dir='C:/Users/ASUS/Desktop/Disease/Dataset/Apple_Fruit_Diseases'):
        self.data_dir = data_dir
        self.device = torch.device('cpu')
        
        # Aggressive augmentation for 95%+ accuracy
        self.train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(0.6),
            transforms.RandomVerticalFlip(0.3),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.2))
        ])
        
        self.val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def create_model(self):
        model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=6)
        
        # Enhanced classifier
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
            nn.Linear(256, 6)
        )
        return model
    
    def train(self, epochs=50, batch_size=32):
        # Load data
        train_dataset = ImageFolder(os.path.join(self.data_dir, 'train'), transform=self.train_transform)
        val_dataset = ImageFolder(os.path.join(self.data_dir, 'validation'), transform=self.val_transform)
        test_dataset = ImageFolder(os.path.join(self.data_dir, 'test'), transform=self.val_transform)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
        
        # Model and training setup
        model = self.create_model()
        optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-3, epochs=epochs, steps_per_epoch=len(train_loader))
        criterion = nn.CrossEntropyLoss(label_smoothing=0.15)
        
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                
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
            
            val_acc = 100. * val_correct / val_total
            print(f'Epoch {epoch+1}: Val Acc: {val_acc:.2f}%')
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), 'best_fast_cpu_model.pth')
            
            if val_acc >= 95.0:
                print(f"🎯 Target achieved: {val_acc:.2f}%")
                break
        
        # Test
        model.load_state_dict(torch.load('best_fast_cpu_model.pth'))
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc='Testing'):
                output = model(data)
                _, predicted = torch.max(output.data, 1)
                test_total += target.size(0)
                test_correct += (predicted == target).sum().item()
        
        test_acc = 100. * test_correct / test_total
        print(f'\nFinal Results:')
        print(f'Best Val Acc: {best_val_acc:.2f}%')
        print(f'Test Acc: {test_acc:.2f}%')
        
        return test_acc >= 95.0

if __name__ == "__main__":
    classifier = FastCPUClassifier()
    success = classifier.train()
    
    if success:
        print("🎉 SUCCESS: 95%+ accuracy achieved!")
    else:
        print("Close! Try running again or increase epochs.")