"""
Skin Condition Predictor
Main inference engine for skin condition detection.
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from models.skin_classifier import SkinClassifier
from preprocessing.transforms import get_inference_transforms, preprocess_pil_image
from config.settings import Settings


class SkinPredictor:
    """
    Skin condition prediction engine.
    
    Handles model loading, preprocessing, and inference.
    """
    
    def __init__(self, settings: Optional[Settings] = None):
        """
        Initialize predictor.
        
        Args:
            settings: Application settings
        """
        self.settings = settings or Settings()
        self.device = self.settings.get_device()
        self.transforms = get_inference_transforms(self.settings.IMAGE_SIZE)
        
        # Load model
        self.model = self._load_model()
        
    def _load_model(self) -> SkinClassifier:
        """Load the classification model."""
        model = SkinClassifier(
            model_name=self.settings.MODEL_NAME,
            num_classes=self.settings.NUM_CLASSES,
            pretrained=not self.settings.model_exists
        )
        
        # Load weights if available
        if self.settings.model_exists:
            model = SkinClassifier.load_from_checkpoint(
                checkpoint_path=str(self.settings.MODEL_WEIGHTS_PATH),
                model_name=self.settings.MODEL_NAME,
                num_classes=self.settings.NUM_CLASSES,
                device=self.settings.DEVICE
            )
        else:
            print(f"⚠️ No trained weights found at {self.settings.MODEL_WEIGHTS_PATH}")
            print("   Using pretrained ImageNet weights. Please train or download model weights.")
            model.to(self.device)
            model.eval()
        
        return model
    
    def predict(
        self,
        image: Image.Image,
        top_k: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Predict skin condition from image.
        
        Args:
            image: PIL Image
            top_k: Number of top predictions to return
            
        Returns:
            Dict mapping condition names to probabilities
        """
        if top_k is None:
            top_k = self.settings.TOP_K_RESULTS
        
        # Preprocess image
        img_tensor = self._preprocess(image)
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)
        
        # Convert to dict
        probs = probabilities.cpu().numpy()[0]
        predictions = {
            self.settings.CLASS_NAMES[i]: float(probs[i])
            for i in range(len(self.settings.CLASS_NAMES))
        }
        
        # Sort by probability and take top_k
        sorted_preds = dict(
            sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:top_k]
        )
        
        return sorted_preds
    
    def predict_batch(
        self,
        images: List[Image.Image],
        batch_size: int = 8
    ) -> List[Dict[str, float]]:
        """
        Predict skin conditions for multiple images.
        
        Args:
            images: List of PIL Images
            batch_size: Batch size for inference
            
        Returns:
            List of prediction dicts
        """
        all_predictions = []
        
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i + batch_size]
            batch_tensors = torch.stack([
                self._preprocess(img) for img in batch_images
            ])
            
            with torch.no_grad():
                outputs = self.model(batch_tensors.squeeze(1))
                probabilities = F.softmax(outputs, dim=1)
            
            for probs in probabilities.cpu().numpy():
                predictions = {
                    self.settings.CLASS_NAMES[j]: float(probs[j])
                    for j in range(len(self.settings.CLASS_NAMES))
                }
                all_predictions.append(predictions)
        
        return all_predictions
    
    def predict_with_confidence(
        self,
        image: Image.Image
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict with confidence level assessment.
        
        Args:
            image: PIL Image
            
        Returns:
            Tuple of (top_condition, confidence, all_predictions)
        """
        predictions = self.predict(image, top_k=self.settings.NUM_CLASSES)
        
        # Get top prediction
        top_condition = max(predictions, key=predictions.get)
        top_confidence = predictions[top_condition]
        
        return top_condition, top_confidence, predictions
    
    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        """
        Preprocess a single image.
        
        Args:
            image: PIL Image
            
        Returns:
            Preprocessed tensor
        """
        # Convert to RGB if needed
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # Apply transforms
        img_tensor = preprocess_pil_image(image, self.transforms)
        
        # Add batch dimension and move to device
        img_tensor = img_tensor.unsqueeze(0).to(self.device)
        
        return img_tensor
    
    def get_risk_assessment(
        self,
        predictions: Dict[str, float]
    ) -> Dict:
        """
        Get risk assessment based on predictions.
        
        Args:
            predictions: Dict of predictions
            
        Returns:
            Risk assessment dict
        """
        high_risk_detected = False
        high_risk_conditions = []
        
        for condition in self.settings.HIGH_RISK_CONDITIONS:
            if condition in predictions:
                confidence = predictions[condition]
                if confidence > self.settings.CONFIDENCE_THRESHOLD:
                    high_risk_detected = True
                    high_risk_conditions.append({
                        "condition": condition,
                        "confidence": confidence
                    })
        
        # Determine overall risk level
        if high_risk_detected:
            max_risk_confidence = max(c["confidence"] for c in high_risk_conditions)
            if max_risk_confidence > 0.7:
                risk_level = "high"
            elif max_risk_confidence > 0.4:
                risk_level = "medium"
            else:
                risk_level = "low"
        else:
            risk_level = "low"
        
        return {
            "risk_level": risk_level,
            "high_risk_detected": high_risk_detected,
            "high_risk_conditions": high_risk_conditions,
            "recommendation": self._get_recommendation(risk_level, high_risk_conditions)
        }
    
    def _get_recommendation(
        self,
        risk_level: str,
        high_risk_conditions: List[Dict]
    ) -> str:
        """Generate recommendation based on risk."""
        if risk_level == "high":
            conditions = ", ".join([c["condition"] for c in high_risk_conditions])
            return (
                f"⚠️ URGENT: Possible {conditions} detected. "
                "Please consult a dermatologist as soon as possible."
            )
        elif risk_level == "medium":
            return (
                "Consider scheduling an appointment with a dermatologist "
                "for a professional evaluation."
            )
        else:
            return (
                "No high-risk conditions detected. "
                "Continue regular skin monitoring and sun protection."
            )
