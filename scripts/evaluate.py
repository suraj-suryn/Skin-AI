"""
Model Evaluation Script
Evaluate trained model on test data.
"""

import os
import sys
from pathlib import Path
import argparse

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_recall_fscore_support
)

from models.skin_classifier import SkinClassifier, HAM10000_CLASSES
from preprocessing.transforms import get_inference_transforms
from config.settings import Settings


def evaluate_single_image(model, image_path, transform, device, class_names):
    """Evaluate a single image."""
    image = Image.open(image_path).convert('RGB')
    img_array = np.array(image)
    
    # Transform
    transformed = transform(image=img_array)
    img_tensor = transformed['image'].unsqueeze(0).to(device)
    
    # Predict
    model.eval()
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_class = probs.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()
    
    return pred_class, confidence, probs[0].cpu().numpy()


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names
    )
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Saved confusion matrix to {save_path}")
    
    plt.show()


def plot_class_distribution(y_true, class_names, save_path=None):
    """Plot class distribution."""
    unique, counts = np.unique(y_true, return_counts=True)
    
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(unique)), counts, color='steelblue')
    plt.xticks(range(len(unique)), [class_names[i] for i in unique], rotation=45, ha='right')
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.title('Class Distribution')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Evaluate skin classifier")
    parser.add_argument("--model-path", type=str, help="Path to model weights")
    parser.add_argument("--data-dir", type=str, help="Path to test data")
    parser.add_argument("--image", type=str, help="Path to single image to evaluate")
    parser.add_argument("--output-dir", type=str, default="evaluation_results")
    args = parser.parse_args()
    
    settings = Settings()
    device = settings.get_device()
    
    # Load model
    model_path = args.model_path or str(settings.MODEL_WEIGHTS_PATH)
    
    if not Path(model_path).exists():
        print(f"❌ Model not found: {model_path}")
        print("Please train a model first using scripts/train.py")
        return
    
    print(f"Loading model from {model_path}")
    model = SkinClassifier.load_from_checkpoint(
        model_path,
        model_name=settings.MODEL_NAME,
        num_classes=settings.NUM_CLASSES,
        device=device
    )
    
    transform = get_inference_transforms(settings.IMAGE_SIZE)
    class_names = HAM10000_CLASSES
    
    # Single image evaluation
    if args.image:
        print(f"\nEvaluating single image: {args.image}")
        pred_class, confidence, probs = evaluate_single_image(
            model, args.image, transform, device, class_names
        )
        
        print(f"\n📊 Prediction Results:")
        print(f"   Class: {class_names[pred_class]}")
        print(f"   Confidence: {confidence:.2%}")
        print(f"\n   All probabilities:")
        for i, (name, prob) in enumerate(zip(class_names, probs)):
            print(f"   {name}: {prob:.2%}")
        return
    
    # Dataset evaluation
    if not args.data_dir:
        print("Please provide --data-dir or --image")
        return
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load metadata
    metadata_path = data_dir / "HAM10000_metadata.csv"
    if not metadata_path.exists():
        print(f"❌ Metadata not found: {metadata_path}")
        return
    
    df = pd.read_csv(metadata_path)
    
    # Class mapping
    class_to_idx = {
        'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3,
        'mel': 4, 'nv': 5, 'vasc': 6
    }
    
    # Find image directory
    image_dir = None
    for subdir in ['HAM10000_images', 'HAM10000_images_part_1', 'images']:
        if (data_dir / subdir).exists():
            image_dir = data_dir / subdir
            break
    
    if image_dir is None:
        print("❌ Image directory not found")
        return
    
    # Evaluate all images
    print(f"\nEvaluating {len(df)} images...")
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        image_path = image_dir / f"{row['image_id']}.jpg"
        
        if not image_path.exists():
            continue
        
        pred_class, confidence, probs = evaluate_single_image(
            model, image_path, transform, device, class_names
        )
        
        true_label = class_to_idx[row['dx']]
        
        all_preds.append(pred_class)
        all_labels.append(true_label)
        all_probs.append(probs)
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted'
    )
    
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    
    print(f"\nOverall Metrics:")
    print(f"   Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall:    {recall:.4f}")
    print(f"   F1 Score:  {f1:.4f}")
    
    print(f"\nPer-Class Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    # Save results
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'predictions': all_preds.tolist(),
        'labels': all_labels.tolist()
    }
    
    import json
    with open(output_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot confusion matrix
    plot_confusion_matrix(
        all_labels, all_preds, class_names,
        save_path=output_dir / 'confusion_matrix.png'
    )
    
    # Plot class distribution
    plot_class_distribution(
        all_labels, class_names,
        save_path=output_dir / 'class_distribution.png'
    )
    
    print(f"\n✅ Results saved to {output_dir}")


if __name__ == "__main__":
    main()
