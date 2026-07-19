"""
Image Transforms
Preprocessing pipelines for training and inference.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image
from typing import Optional

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_inference_transforms(image_size: int = 384) -> A.Compose:
    """
    Get transforms for inference.
    
    Args:
        image_size: Target image size
        
    Returns:
        Albumentations Compose transform
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])


def get_training_transforms(image_size: int = 384) -> A.Compose:
    """
    Get transforms for training with augmentation.
    
    Args:
        image_size: Target image size
        
    Returns:
        Albumentations Compose transform
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1,
            rotate_limit=15,
            p=0.5
        ),
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=1
            ),
            A.HueSaturationValue(
                hue_shift_limit=20,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=1
            ),
        ], p=0.5),
        A.OneOf([
            A.GaussNoise(var_limit=(10, 50), p=1),
            A.GaussianBlur(blur_limit=(3, 5), p=1),
        ], p=0.3),
        A.CoarseDropout(
            max_holes=8,
            max_height=image_size // 16,
            max_width=image_size // 16,
            min_holes=1,
            p=0.3
        ),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])


def get_validation_transforms(image_size: int = 384) -> A.Compose:
    """
    Get transforms for validation (same as inference).
    
    Args:
        image_size: Target image size
        
    Returns:
        Albumentations Compose transform
    """
    return get_inference_transforms(image_size)


def preprocess_pil_image(
    image: Image.Image,
    transforms: Optional[A.Compose] = None,
    image_size: int = 384
) -> np.ndarray:
    """
    Preprocess a PIL Image.
    
    Args:
        image: PIL Image
        transforms: Optional Albumentations transform
        image_size: Target image size if no transforms provided
        
    Returns:
        Preprocessed numpy array or tensor
    """
    # Convert to RGB if needed
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # Convert to numpy
    img_array = np.array(image)
    
    # Apply transforms
    if transforms is None:
        transforms = get_inference_transforms(image_size)
    
    transformed = transforms(image=img_array)
    
    return transformed["image"]


def denormalize_image(
    tensor: np.ndarray,
    mean: list = IMAGENET_MEAN,
    std: list = IMAGENET_STD
) -> np.ndarray:
    """
    Denormalize image tensor for visualization.
    
    Args:
        tensor: Normalized image tensor (C, H, W) or (H, W, C)
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Denormalized image array (H, W, C) in range [0, 255]
    """
    mean = np.array(mean)
    std = np.array(std)
    
    # Handle different tensor formats
    if tensor.shape[0] == 3:  # (C, H, W)
        tensor = tensor.transpose(1, 2, 0)
    
    # Denormalize
    img = tensor * std + mean
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    
    return img
