"""
Quick Demo Script
Run a quick demo without the full UI.
"""

import sys
from pathlib import Path
import argparse

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from PIL import Image
import torch

from models.skin_classifier import SkinClassifier, HAM10000_CLASSES
from preprocessing.transforms import get_inference_transforms
from config.settings import Settings


def demo(image_path: str):
    """Run prediction on a single image."""
    settings = Settings()
    
    print("🔬 Skin-AI Quick Demo")
    print("=" * 50)
    
    # Check if image exists
    image_path = Path(image_path)
    if not image_path.exists():
        print(f"❌ Image not found: {image_path}")
        return
    
    # Load image
    print(f"📸 Loading image: {image_path}")
    image = Image.open(image_path).convert('RGB')
    print(f"   Size: {image.size}")
    
    # Load model
    print(f"🧠 Loading model...")
    device = settings.get_device()
    
    model = SkinClassifier(
        model_name=settings.MODEL_NAME,
        num_classes=settings.NUM_CLASSES,
        pretrained=True  # Use pretrained if no weights
    )
    
    if settings.model_exists:
        checkpoint = torch.load(settings.MODEL_WEIGHTS_PATH, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"   ✅ Loaded weights from {settings.MODEL_WEIGHTS_PATH}")
    else:
        print(f"   ⚠️ No trained weights found, using ImageNet pretrained")
    
    model.to(device)
    model.eval()
    
    # Preprocess
    transform = get_inference_transforms(settings.IMAGE_SIZE)
    img_array = Image.open(image_path).convert('RGB')
    import numpy as np
    img_np = np.array(img_array)
    transformed = transform(image=img_np)
    img_tensor = transformed['image'].unsqueeze(0).to(device)
    
    # Predict
    print(f"🔍 Running prediction...")
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
    
    # Show results
    print(f"\n📊 Results:")
    print("-" * 40)
    
    sorted_indices = torch.argsort(probs, descending=True)
    
    for i, idx in enumerate(sorted_indices[:5]):
        name = HAM10000_CLASSES[idx]
        prob = probs[idx].item()
        bar = "█" * int(prob * 20)
        
        # Highlight high-risk conditions
        marker = ""
        if name in ["Melanoma", "Basal Cell Carcinoma"]:
            if prob > 0.3:
                marker = " ⚠️ HIGH RISK"
        
        print(f"   {i+1}. {name}: {prob:.1%} {bar}{marker}")
    
    print("-" * 40)
    
    # Get top prediction
    top_idx = sorted_indices[0].item()
    top_name = HAM10000_CLASSES[top_idx]
    top_prob = probs[top_idx].item()
    
    print(f"\n💡 Top Prediction: {top_name} ({top_prob:.1%})")
    
    # Advice
    if top_name in ["Melanoma", "Basal Cell Carcinoma"] and top_prob > 0.3:
        print("\n⚠️ IMPORTANT: Please consult a dermatologist as soon as possible.")
    elif top_prob < 0.5:
        print("\n📝 Note: Low confidence. Consider taking a clearer photo.")
    
    print("\n⚕️ Disclaimer: This is for educational purposes only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Skin-AI Quick Demo")
    parser.add_argument("image", type=str, help="Path to image file")
    args = parser.parse_args()
    
    demo(args.image)
