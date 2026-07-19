"""
Image Quality Checker
Validates image quality before processing.
"""

import numpy as np
from PIL import Image
from typing import Dict, Tuple
import cv2


def check_image_quality(
    image: Image.Image,
    min_size: int = 64,
    max_size: int = 4096,
    min_brightness: float = 0.1,
    max_brightness: float = 0.9,
    min_contrast: float = 0.05,
    blur_threshold: float = 100.0
) -> Dict:
    """
    Check image quality for skin analysis.
    
    Args:
        image: PIL Image to check
        min_size: Minimum acceptable dimension
        max_size: Maximum acceptable dimension
        min_brightness: Minimum average brightness (0-1)
        max_brightness: Maximum average brightness (0-1)
        min_contrast: Minimum contrast (std of pixel values)
        blur_threshold: Laplacian variance threshold for blur detection
        
    Returns:
        Dict with quality check results
    """
    result = {
        "is_valid": True,
        "message": "Image quality OK",
        "checks": {}
    }
    
    # Convert to RGB if needed
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # Convert to numpy
    img_array = np.array(image)
    
    # Check 1: Size
    height, width = img_array.shape[:2]
    result["checks"]["size"] = {
        "width": width,
        "height": height,
        "passed": min_size <= min(width, height) <= max_size
    }
    
    if not result["checks"]["size"]["passed"]:
        if min(width, height) < min_size:
            result["is_valid"] = False
            result["message"] = f"Image too small ({width}x{height}). Minimum size: {min_size}px"
            return result
        elif min(width, height) > max_size:
            result["message"] = "Image will be resized (very large)"
    
    # Check 2: Brightness
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    brightness = gray.mean() / 255.0
    result["checks"]["brightness"] = {
        "value": brightness,
        "passed": min_brightness <= brightness <= max_brightness
    }
    
    if brightness < min_brightness:
        result["is_valid"] = False
        result["message"] = "Image too dark. Please use better lighting."
        return result
    elif brightness > max_brightness:
        result["is_valid"] = False
        result["message"] = "Image overexposed. Please reduce lighting."
        return result
    
    # Check 3: Contrast
    contrast = gray.std() / 255.0
    result["checks"]["contrast"] = {
        "value": contrast,
        "passed": contrast >= min_contrast
    }
    
    if contrast < min_contrast:
        result["is_valid"] = False
        result["message"] = "Image has very low contrast. Please take a clearer photo."
        return result
    
    # Check 4: Blur detection (Laplacian variance)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    is_blurry = laplacian_var < blur_threshold
    result["checks"]["blur"] = {
        "laplacian_variance": laplacian_var,
        "is_blurry": is_blurry,
        "passed": not is_blurry
    }
    
    if is_blurry:
        result["is_valid"] = False
        result["message"] = "Image is blurry. Please hold camera steady and focus properly."
        return result
    
    # Check 5: Color distribution (detect grayscale images)
    r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
    color_variance = np.std([r.mean(), g.mean(), b.mean()])
    is_grayscale = color_variance < 5
    result["checks"]["color"] = {
        "color_variance": color_variance,
        "is_grayscale": is_grayscale,
        "passed": True  # We accept grayscale but note it
    }
    
    if is_grayscale:
        result["message"] = "Image appears to be grayscale. Color images work better."
    
    return result


def estimate_skin_presence(image: Image.Image) -> Tuple[float, Dict]:
    """
    Estimate if the image contains skin.
    Uses simple color-based heuristics.
    
    Args:
        image: PIL Image
        
    Returns:
        Tuple of (skin percentage, detailed results)
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    img_array = np.array(image)
    
    # Convert to different color spaces
    hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
    ycrcb = cv2.cvtColor(img_array, cv2.COLOR_RGB2YCrCb)
    
    # Skin detection using multiple color space rules
    # Rule 1: HSV bounds for skin
    lower_hsv = np.array([0, 20, 70], dtype=np.uint8)
    upper_hsv = np.array([20, 255, 255], dtype=np.uint8)
    mask_hsv = cv2.inRange(hsv, lower_hsv, upper_hsv)
    
    # Rule 2: YCrCb bounds for skin
    lower_ycrcb = np.array([0, 133, 77], dtype=np.uint8)
    upper_ycrcb = np.array([255, 173, 127], dtype=np.uint8)
    mask_ycrcb = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)
    
    # Combine masks
    skin_mask = cv2.bitwise_and(mask_hsv, mask_ycrcb)
    
    # Calculate percentage
    total_pixels = img_array.shape[0] * img_array.shape[1]
    skin_pixels = np.sum(skin_mask > 0)
    skin_percentage = skin_pixels / total_pixels
    
    results = {
        "skin_percentage": skin_percentage,
        "skin_pixels": int(skin_pixels),
        "total_pixels": total_pixels,
        "has_skin": skin_percentage > 0.1  # At least 10% skin
    }
    
    return skin_percentage, results


def get_image_stats(image: Image.Image) -> Dict:
    """
    Get detailed image statistics.
    
    Args:
        image: PIL Image
        
    Returns:
        Dict with image statistics
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    img_array = np.array(image)
    
    stats = {
        "size": {
            "width": image.width,
            "height": image.height,
            "aspect_ratio": image.width / image.height
        },
        "color": {
            "mean_r": float(img_array[:,:,0].mean()),
            "mean_g": float(img_array[:,:,1].mean()),
            "mean_b": float(img_array[:,:,2].mean()),
            "std_r": float(img_array[:,:,0].std()),
            "std_g": float(img_array[:,:,1].std()),
            "std_b": float(img_array[:,:,2].std())
        },
        "brightness": float(img_array.mean() / 255.0),
        "contrast": float(img_array.std() / 255.0),
        "mode": image.mode,
        "format": image.format
    }
    
    return stats
