"""
Model Training Script
Train skin classifier on HAM10000 dataset.
"""

import os
import sys
from pathlib import Path
import argparse

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from models.skin_classifier import SkinClassifier, HAM10000_CLASSES
from preprocessing.transforms import get_training_transforms, get_validation_transforms
from config.settings import Settings


class HAM10000Dataset(Dataset):
    """HAM10000 skin lesion dataset."""
    
    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: Path,
        transform=None,
        class_to_idx: dict = None
    ):
        self.df = df
        self.image_dir = Path(image_dir)
        self.transform = transform
        
        # Create class mapping
        if class_to_idx is None:
            classes = sorted(df['dx'].unique())
            self.class_to_idx = {c: i for i, c in enumerate(classes)}
        else:
            self.class_to_idx = class_to_idx
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        image_id = row['image_id']
        image_path = self.image_dir / f"{image_id}.jpg"
        
        image = Image.open(image_path).convert('RGB')
        image = np.array(image)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        # Get label
        label = self.class_to_idx[row['dx']]
        
        return image, label


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'loss': running_loss / (pbar.n + 1),
            'acc': 100. * correct / total
        })
    
    return running_loss / len(dataloader), 100. * correct / total


def validate(model, dataloader, criterion, device):
    """Validate model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validation"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = 100. * correct / total
    
    return running_loss / len(dataloader), accuracy, all_preds, all_labels


def main():
    parser = argparse.ArgumentParser(description="Train skin classifier")
    parser.add_argument("--data-dir", type=str, required=True, help="Path to HAM10000 data")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--image-size", type=int, default=384, help="Image size")
    parser.add_argument("--output", type=str, default="models/weights/skin_model.pth")
    args = parser.parse_args()
    
    # Settings
    settings = Settings()
    device = settings.get_device()
    print(f"Using device: {device}")
    
    # Load metadata
    data_dir = Path(args.data_dir)
    metadata_path = data_dir / "HAM10000_metadata.csv"
    
    if not metadata_path.exists():
        print(f"❌ Metadata file not found: {metadata_path}")
        print("Please download HAM10000 dataset from Kaggle")
        return
    
    df = pd.read_csv(metadata_path)
    print(f"Loaded {len(df)} samples")
    
    # Class mapping
    class_to_idx = {
        'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3,
        'mel': 4, 'nv': 5, 'vasc': 6
    }
    
    # Train/val split
    train_df, val_df = train_test_split(
        df, test_size=0.2, stratify=df['dx'], random_state=42
    )
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")
    
    # Find image directory
    image_dir = None
    for subdir in ['HAM10000_images', 'HAM10000_images_part_1', 'images']:
        if (data_dir / subdir).exists():
            image_dir = data_dir / subdir
            break
    
    if image_dir is None:
        print("❌ Image directory not found")
        return
    
    print(f"Image directory: {image_dir}")
    
    # Create datasets
    train_dataset = HAM10000Dataset(
        train_df, image_dir,
        transform=get_training_transforms(args.image_size),
        class_to_idx=class_to_idx
    )
    
    val_dataset = HAM10000Dataset(
        val_df, image_dir,
        transform=get_validation_transforms(args.image_size),
        class_to_idx=class_to_idx
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=4, pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=4, pin_memory=True
    )
    
    # Create model
    model = SkinClassifier(
        model_name=settings.MODEL_NAME,
        num_classes=settings.NUM_CLASSES,
        pretrained=True
    ).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    # Training loop
    best_acc = 0.0
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        val_loss, val_acc, preds, labels = validate(
            model, val_loader, criterion, device
        )
        
        scheduler.step()
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            model.save_checkpoint(
                str(output_path),
                optimizer=optimizer,
                epoch=epoch,
                metrics={'val_acc': val_acc, 'val_loss': val_loss}
            )
            print(f"✅ Saved best model (acc: {val_acc:.2f}%)")
    
    # Final evaluation
    print("\n" + "=" * 50)
    print("Final Evaluation")
    print("=" * 50)
    
    _, final_acc, preds, labels = validate(model, val_loader, criterion, device)
    
    print(f"\nFinal Accuracy: {final_acc:.2f}%")
    print("\nClassification Report:")
    print(classification_report(
        labels, preds, target_names=HAM10000_CLASSES
    ))


if __name__ == "__main__":
    main()
