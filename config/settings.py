"""
Application Settings
Centralized configuration for Skin-AI.
"""

import os
import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import List


@dataclass
class Settings:
    """Application settings."""
    
    # Paths
    BASE_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    MODEL_WEIGHTS_PATH: Path = field(default=None)
    DATA_DIR: Path = field(default=None)
    
    # Model settings
    MODEL_NAME: str = "efficientnet_b4"
    NUM_CLASSES: int = 7
    IMAGE_SIZE: int = 384
    
    # Inference settings
    CONFIDENCE_THRESHOLD: float = 0.3
    TOP_K_RESULTS: int = 5
    
    # Device
    DEVICE: str = field(default=None)
    
    # Server settings
    HOST: str = "0.0.0.0"
    PORT: int = 7860
    SHARE: bool = False  # Set True to create public URL
    
    # Class labels (HAM10000)
    CLASS_NAMES: List[str] = field(default_factory=lambda: [
        "Actinic Keratosis",
        "Basal Cell Carcinoma", 
        "Benign Keratosis",
        "Dermatofibroma",
        "Melanoma",
        "Melanocytic Nevi",
        "Vascular Lesions"
    ])
    
    # High-risk conditions (require urgent attention)
    HIGH_RISK_CONDITIONS: List[str] = field(default_factory=lambda: [
        "Melanoma",
        "Basal Cell Carcinoma"
    ])
    
    def __post_init__(self):
        """Initialize computed fields."""
        # Set paths
        if self.MODEL_WEIGHTS_PATH is None:
            self.MODEL_WEIGHTS_PATH = self.BASE_DIR / "models" / "weights" / "skin_model.pth"
        
        if self.DATA_DIR is None:
            self.DATA_DIR = self.BASE_DIR / "data"
        
        # Set device
        if self.DEVICE is None:
            self.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Create directories
        self.MODEL_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        (self.DATA_DIR / "sample_images").mkdir(parents=True, exist_ok=True)
    
    @property
    def model_exists(self) -> bool:
        """Check if model weights exist."""
        return self.MODEL_WEIGHTS_PATH.exists()
    
    def get_device(self) -> torch.device:
        """Get torch device."""
        return torch.device(self.DEVICE)


# Normalization parameters (ImageNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# HAM10000 specific normalization (optional, use ImageNet for transfer learning)
HAM10000_MEAN = [0.7635, 0.5461, 0.5705]
HAM10000_STD = [0.1409, 0.1520, 0.1695]
