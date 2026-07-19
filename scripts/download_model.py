"""
Download Pre-trained Model Weights
Downloads model weights from a hosted location or creates placeholder.
"""

import os
import sys
from pathlib import Path
import requests
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Settings


def download_file(url: str, destination: Path, chunk_size: int = 8192):
    """
    Download file with progress bar.
    
    Args:
        url: URL to download from
        destination: Local path to save file
        chunk_size: Download chunk size
    """
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    
    destination.parent.mkdir(parents=True, exist_ok=True)
    
    with open(destination, 'wb') as f:
        with tqdm(total=total_size, unit='B', unit_scale=True, desc=destination.name) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def create_placeholder_weights(settings: Settings):
    """
    Create placeholder file with instructions.
    """
    weights_path = settings.MODEL_WEIGHTS_PATH
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    
    readme_path = weights_path.parent / "README.md"
    
    readme_content = """# Model Weights

## Option 1: Train Your Own Model

1. Download HAM10000 dataset from Kaggle:
   https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

2. Open `notebooks/train_model.ipynb` in Google Colab

3. Follow the training steps

4. Download the trained `skin_model.pth` to this folder

## Option 2: Download Pre-trained Weights

If pre-trained weights are available, they will be downloaded automatically.

## File Format

The model expects a PyTorch state dict with the following format:
```python
{
    "model_state_dict": ...,
    "model_name": "efficientnet_b4",
    "num_classes": 7,
    "epoch": ...,
    "metrics": {...}
}
```

Or a simple state dict that can be loaded directly.

## Classes (HAM10000)

| Index | Code  | Name                    |
|-------|-------|-------------------------|
| 0     | akiec | Actinic Keratosis       |
| 1     | bcc   | Basal Cell Carcinoma    |
| 2     | bkl   | Benign Keratosis        |
| 3     | df    | Dermatofibroma          |
| 4     | mel   | Melanoma                |
| 5     | nv    | Melanocytic Nevi        |
| 6     | vasc  | Vascular Lesions        |
"""
    
    with open(readme_path, 'w') as f:
        f.write(readme_content)
    
    print(f"✅ Created README at {readme_path}")
    print(f"⚠️ Model weights not found. Please train a model or download weights.")
    print(f"   See {readme_path} for instructions.")


def main():
    """Main download function."""
    print("🔬 Skin-AI Model Weight Downloader")
    print("=" * 50)
    
    settings = Settings()
    weights_path = settings.MODEL_WEIGHTS_PATH
    
    # Check if weights already exist
    if weights_path.exists():
        print(f"✅ Model weights already exist at {weights_path}")
        return
    
    # Try to download from hosted location
    # Replace with actual URL when weights are hosted
    HOSTED_WEIGHTS_URL = None  # "https://your-storage.com/skin_model.pth"
    
    if HOSTED_WEIGHTS_URL:
        print(f"📥 Downloading model weights from {HOSTED_WEIGHTS_URL}")
        try:
            download_file(HOSTED_WEIGHTS_URL, weights_path)
            print(f"✅ Downloaded weights to {weights_path}")
            return
        except Exception as e:
            print(f"❌ Download failed: {e}")
    
    # Create placeholder with instructions
    create_placeholder_weights(settings)
    
    print("\n" + "=" * 50)
    print("📝 Next Steps:")
    print("1. Train a model using notebooks/train_model.ipynb")
    print("2. Save the trained weights to models/weights/skin_model.pth")
    print("3. Run the app: python app.py")


if __name__ == "__main__":
    main()
