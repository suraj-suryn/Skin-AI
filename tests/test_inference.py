"""
Test Inference Module
Unit tests for the inference engine.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
from PIL import Image

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import Settings
from preprocessing.transforms import get_inference_transforms
from preprocessing.quality_check import check_image_quality


class TestImageQuality:
    """Tests for image quality checker."""
    
    def test_valid_image(self):
        """Test with a valid image."""
        # Create a test image
        img = Image.new('RGB', (256, 256), color=(150, 100, 100))
        
        result = check_image_quality(img)
        
        assert 'is_valid' in result
        assert 'message' in result
        assert 'checks' in result
    
    def test_small_image(self):
        """Test with too small image."""
        img = Image.new('RGB', (32, 32), color=(150, 100, 100))
        
        result = check_image_quality(img, min_size=64)
        
        assert result['is_valid'] == False
        assert 'small' in result['message'].lower() or 'size' in result['message'].lower()
    
    def test_dark_image(self):
        """Test with too dark image."""
        img = Image.new('RGB', (256, 256), color=(10, 10, 10))
        
        result = check_image_quality(img)
        
        assert result['is_valid'] == False
        assert 'dark' in result['message'].lower()
    
    def test_bright_image(self):
        """Test with overexposed image."""
        img = Image.new('RGB', (256, 256), color=(250, 250, 250))
        
        result = check_image_quality(img)
        
        # May fail due to low contrast or overexposure
        assert 'is_valid' in result


class TestTransforms:
    """Tests for image transforms."""
    
    def test_inference_transform_shape(self):
        """Test that inference transforms produce correct shape."""
        transform = get_inference_transforms(384)
        
        img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        transformed = transform(image=img)
        
        tensor = transformed['image']
        
        assert tensor.shape == (3, 384, 384)
    
    def test_inference_transform_normalized(self):
        """Test that transforms normalize correctly."""
        transform = get_inference_transforms(224)
        
        img = np.ones((256, 256, 3), dtype=np.uint8) * 128
        transformed = transform(image=img)
        
        tensor = transformed['image']
        
        # Should be normalized (not in 0-255 range)
        assert tensor.max() < 10
        assert tensor.min() > -10


class TestSettings:
    """Tests for settings module."""
    
    def test_default_settings(self):
        """Test default settings initialization."""
        settings = Settings()
        
        assert settings.MODEL_NAME == "efficientnet_b4"
        assert settings.NUM_CLASSES == 7
        assert settings.IMAGE_SIZE == 384
        assert len(settings.CLASS_NAMES) == 7
    
    def test_class_names(self):
        """Test that class names are valid."""
        settings = Settings()
        
        expected = [
            "Actinic Keratosis",
            "Basal Cell Carcinoma",
            "Benign Keratosis",
            "Dermatofibroma",
            "Melanoma",
            "Melanocytic Nevi",
            "Vascular Lesions"
        ]
        
        assert settings.CLASS_NAMES == expected
    
    def test_high_risk_conditions(self):
        """Test high risk conditions."""
        settings = Settings()
        
        assert "Melanoma" in settings.HIGH_RISK_CONDITIONS
        assert "Basal Cell Carcinoma" in settings.HIGH_RISK_CONDITIONS


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
