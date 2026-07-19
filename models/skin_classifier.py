"""
Skin Classifier Model
EfficientNet-B4 based classifier for skin condition detection.
"""

import torch
import torch.nn as nn
import timm
from pathlib import Path
from typing import Optional


class SkinClassifier(nn.Module):
    """
    Skin condition classifier using EfficientNet backbone.
    
    Attributes:
        model_name: Name of the timm model to use
        num_classes: Number of skin condition classes
        pretrained: Whether to load pretrained weights
    """
    
    def __init__(
        self,
        model_name: str = "efficientnet_b4",
        num_classes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        
        # Create base model
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout
        )
        
        # Get the number of features from the classifier
        if hasattr(self.model, 'classifier'):
            in_features = self.model.classifier.in_features
            self.model.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes)
            )
        elif hasattr(self.model, 'fc'):
            in_features = self.model.fc.in_features
            self.model.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.model(x)
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before the classifier."""
        return self.model.forward_features(x)
    
    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str,
        model_name: str = "efficientnet_b4",
        num_classes: int = 7,
        device: str = "cpu"
    ) -> "SkinClassifier":
        """
        Load model from checkpoint file.
        
        Args:
            checkpoint_path: Path to .pth file
            model_name: Model architecture name
            num_classes: Number of classes
            device: Device to load model on
            
        Returns:
            Loaded SkinClassifier model
        """
        model = cls(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=False
        )
        
        checkpoint_path = Path(checkpoint_path)
        if checkpoint_path.exists():
            state_dict = torch.load(checkpoint_path, map_location=device)
            
            # Handle different checkpoint formats
            if "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            elif "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            
            model.load_state_dict(state_dict, strict=False)
            print(f"✅ Loaded checkpoint from {checkpoint_path}")
        else:
            print(f"⚠️ Checkpoint not found at {checkpoint_path}, using random weights")
        
        model.to(device)
        model.eval()
        
        return model
    
    def save_checkpoint(
        self,
        save_path: str,
        optimizer: Optional[torch.optim.Optimizer] = None,
        epoch: Optional[int] = None,
        metrics: Optional[dict] = None
    ):
        """
        Save model checkpoint.
        
        Args:
            save_path: Path to save checkpoint
            optimizer: Optional optimizer state
            epoch: Optional epoch number
            metrics: Optional training metrics
        """
        checkpoint = {
            "model_state_dict": self.state_dict(),
            "model_name": self.model_name,
            "num_classes": self.num_classes,
        }
        
        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
        if epoch is not None:
            checkpoint["epoch"] = epoch
        if metrics is not None:
            checkpoint["metrics"] = metrics
        
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save(checkpoint, save_path)
        print(f"✅ Saved checkpoint to {save_path}")


# Class labels for HAM10000 dataset
HAM10000_CLASSES = [
    "Actinic Keratosis",      # akiec
    "Basal Cell Carcinoma",   # bcc
    "Benign Keratosis",       # bkl
    "Dermatofibroma",         # df
    "Melanoma",               # mel
    "Melanocytic Nevi",       # nv
    "Vascular Lesions"        # vasc
]

# Class descriptions
CLASS_DESCRIPTIONS = {
    "Actinic Keratosis": "Rough, scaly patches caused by sun damage. Pre-cancerous.",
    "Basal Cell Carcinoma": "Most common type of skin cancer. Usually appears as a pearly bump.",
    "Benign Keratosis": "Non-cancerous skin growths like seborrheic keratosis.",
    "Dermatofibroma": "Harmless, firm bumps that can be brown or reddish.",
    "Melanoma": "⚠️ Serious skin cancer. Irregular moles that change over time.",
    "Melanocytic Nevi": "Common moles. Usually harmless but should be monitored.",
    "Vascular Lesions": "Blood vessel abnormalities like cherry angiomas or hemangiomas."
}

# Risk levels
RISK_LEVELS = {
    "Actinic Keratosis": "medium",
    "Basal Cell Carcinoma": "high",
    "Benign Keratosis": "low",
    "Dermatofibroma": "low",
    "Melanoma": "high",
    "Melanocytic Nevi": "low",
    "Vascular Lesions": "low"
}
