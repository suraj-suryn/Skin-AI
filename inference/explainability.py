"""
Explainability Module
Grad-CAM visualization for model explanations.
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
from typing import Optional, Tuple, List
from pathlib import Path

from models.skin_classifier import SkinClassifier
from preprocessing.transforms import get_inference_transforms, preprocess_pil_image
from config.settings import Settings


class GradCAMExplainer:
    """
    Grad-CAM based model explainability.
    
    Generates heatmaps showing which regions the model focuses on.
    """
    
    def __init__(
        self,
        model: SkinClassifier,
        settings: Optional[Settings] = None,
        target_layer: Optional[str] = None
    ):
        """
        Initialize explainer.
        
        Args:
            model: The skin classifier model
            settings: Application settings
            target_layer: Name of layer to use for Grad-CAM (auto-detected if None)
        """
        self.model = model
        self.settings = settings or Settings()
        self.device = self.settings.get_device()
        self.transforms = get_inference_transforms(self.settings.IMAGE_SIZE)
        
        # Find target layer
        self.target_layer = self._get_target_layer(target_layer)
        
        # Storage for activations and gradients
        self.activations = None
        self.gradients = None
        
        # Register hooks
        self._register_hooks()
    
    def _get_target_layer(self, target_layer: Optional[str] = None):
        """Get the target layer for Grad-CAM."""
        if target_layer is not None:
            return dict(self.model.named_modules())[target_layer]
        
        # Auto-detect: use the last convolutional layer
        # For EfficientNet, this is typically in the features
        model = self.model.model
        
        if hasattr(model, 'conv_head'):
            return model.conv_head
        elif hasattr(model, 'features'):
            # Get last feature block
            return model.features[-1]
        elif hasattr(model, 'layer4'):
            # ResNet style
            return model.layer4[-1]
        else:
            # Fallback: try to find last conv layer
            last_conv = None
            for module in model.modules():
                if isinstance(module, torch.nn.Conv2d):
                    last_conv = module
            return last_conv
    
    def _register_hooks(self):
        """Register forward and backward hooks."""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def generate_heatmap(
        self,
        image: Image.Image,
        target_class: Optional[int] = None,
        alpha: float = 0.5
    ) -> Image.Image:
        """
        Generate Grad-CAM heatmap for an image.
        
        Args:
            image: Input PIL Image
            target_class: Class to explain (None = top prediction)
            alpha: Heatmap overlay transparency
            
        Returns:
            PIL Image with heatmap overlay
        """
        # Preprocess image
        img_tensor = self._preprocess(image)
        img_tensor.requires_grad = True
        
        # Forward pass
        self.model.eval()
        output = self.model(img_tensor)
        
        # Determine target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Generate CAM
        cam = self._compute_cam()
        
        # Overlay on original image
        result = self._overlay_heatmap(image, cam, alpha)
        
        return result
    
    def _compute_cam(self) -> np.ndarray:
        """Compute the Grad-CAM."""
        # Global average pooling of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        
        # Weighted combination of activations
        cam = (weights * self.activations).sum(dim=1).squeeze()
        
        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam.cpu().numpy()
        
        # Normalize to [0, 1]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam
    
    def _overlay_heatmap(
        self,
        image: Image.Image,
        cam: np.ndarray,
        alpha: float = 0.5
    ) -> Image.Image:
        """Overlay heatmap on original image."""
        # Resize CAM to match image size
        cam_resized = cv2.resize(cam, (image.width, image.height))
        
        # Apply colormap
        heatmap = cv2.applyColorMap(
            np.uint8(255 * cam_resized),
            cv2.COLORMAP_JET
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Blend with original image
        img_array = np.array(image.convert("RGB"))
        blended = cv2.addWeighted(img_array, 1 - alpha, heatmap, alpha, 0)
        
        return Image.fromarray(blended)
    
    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image for inference."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        img_tensor = preprocess_pil_image(image, self.transforms)
        img_tensor = img_tensor.unsqueeze(0).to(self.device)
        
        return img_tensor
    
    def generate_multi_class_heatmaps(
        self,
        image: Image.Image,
        top_k: int = 3
    ) -> List[Tuple[str, float, Image.Image]]:
        """
        Generate heatmaps for top-k predicted classes.
        
        Args:
            image: Input PIL Image
            top_k: Number of top classes to explain
            
        Returns:
            List of (class_name, probability, heatmap_image) tuples
        """
        # Get predictions
        img_tensor = self._preprocess(image)
        
        with torch.no_grad():
            output = self.model(img_tensor)
            probs = F.softmax(output, dim=1)[0]
        
        # Get top-k classes
        top_probs, top_indices = probs.topk(top_k)
        
        results = []
        for idx, prob in zip(top_indices.tolist(), top_probs.tolist()):
            class_name = self.settings.CLASS_NAMES[idx]
            heatmap = self.generate_heatmap(image, target_class=idx)
            results.append((class_name, prob, heatmap))
        
        return results


def visualize_attention(
    image: Image.Image,
    attention_map: np.ndarray,
    alpha: float = 0.6
) -> Image.Image:
    """
    Visualize attention map on image.
    
    Args:
        image: Original PIL Image
        attention_map: 2D attention weights
        alpha: Transparency
        
    Returns:
        Image with attention overlay
    """
    # Normalize attention
    att = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)
    
    # Resize to image size
    att_resized = cv2.resize(att, (image.width, image.height))
    
    # Create heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * att_resized), cv2.COLORMAP_VIRIDIS)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Blend
    img_array = np.array(image.convert("RGB"))
    blended = cv2.addWeighted(img_array, 1 - alpha, heatmap, alpha, 0)
    
    return Image.fromarray(blended)
