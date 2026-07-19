"""
Skin-AI: AI-powered Skin Condition Detection
Main Application Entry Point
"""

import gradio as gr
import torch
from PIL import Image
import numpy as np
from pathlib import Path

from models.skin_classifier import SkinClassifier
from preprocessing.transforms import get_inference_transforms
from preprocessing.quality_check import check_image_quality
from inference.predictor import SkinPredictor
from inference.explainability import GradCAMExplainer
from config.settings import Settings

# Initialize settings
settings = Settings()

# Initialize model and predictor
print("🔬 Loading Skin-AI model...")
predictor = SkinPredictor(settings)
explainer = GradCAMExplainer(predictor.model, settings)
print("✅ Model loaded successfully!")


def analyze_skin(image: Image.Image, show_heatmap: bool = True):
    """
    Analyze skin condition from uploaded image.
    
    Args:
        image: PIL Image from user
        show_heatmap: Whether to show Grad-CAM explanation
        
    Returns:
        Tuple of (predictions dict, heatmap image or None, advice text)
    """
    if image is None:
        return None, None, "⚠️ Please upload an image."
    
    # Check image quality
    quality_result = check_image_quality(image)
    if not quality_result["is_valid"]:
        return None, None, f"⚠️ Image quality issue: {quality_result['message']}"
    
    # Run prediction
    predictions = predictor.predict(image)
    
    # Generate heatmap if requested
    heatmap = None
    if show_heatmap:
        heatmap = explainer.generate_heatmap(image)
    
    # Generate advice based on predictions
    advice = generate_advice(predictions)
    
    return predictions, heatmap, advice


def generate_advice(predictions: dict) -> str:
    """Generate medical advice based on predictions."""
    
    # Get top prediction
    top_condition = max(predictions, key=predictions.get)
    top_confidence = predictions[top_condition]
    
    # High-risk conditions
    high_risk = ["Melanoma", "Basal Cell Carcinoma", "Squamous Cell Carcinoma"]
    
    advice_parts = []
    
    # Check for high-risk conditions
    for condition in high_risk:
        if condition in predictions and predictions[condition] > 0.3:
            advice_parts.append(
                f"⚠️ **IMPORTANT**: The analysis suggests possible {condition} "
                f"({predictions[condition]:.1%} confidence). "
                "Please consult a dermatologist as soon as possible."
            )
    
    # General advice
    if top_confidence > 0.7:
        advice_parts.append(
            f"📊 **Top Result**: {top_condition} ({top_confidence:.1%} confidence)"
        )
    elif top_confidence > 0.4:
        advice_parts.append(
            f"📊 **Possible**: {top_condition} ({top_confidence:.1%} confidence). "
            "Consider consulting a dermatologist for confirmation."
        )
    else:
        advice_parts.append(
            "📊 **Uncertain**: The model is not confident about this image. "
            "Please try with a clearer photo or consult a dermatologist."
        )
    
    # Disclaimer
    advice_parts.append(
        "\n\n---\n"
        "⚕️ **Disclaimer**: This is an AI tool for educational purposes only. "
        "It is NOT a substitute for professional medical advice. "
        "Always consult a qualified dermatologist for skin concerns."
    )
    
    return "\n\n".join(advice_parts)


def create_interface():
    """Create Gradio interface."""
    
    with gr.Blocks(
        title="Skin-AI: Skin Condition Detector",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container { max-width: 900px !important; }
        .disclaimer { 
            background-color: #fff3cd; 
            padding: 10px; 
            border-radius: 5px;
            margin-bottom: 15px;
        }
        """
    ) as app:
        
        # Header
        gr.Markdown(
            """
            # 🔬 Skin-AI: Skin Condition Detector
            
            Upload a photo of your skin concern for AI-powered analysis.
            
            <div class="disclaimer">
            ⚠️ <b>Important:</b> This tool is for educational purposes only and is NOT a substitute 
            for professional medical advice. Always consult a dermatologist for skin concerns.
            </div>
            """
        )
        
        with gr.Row():
            # Left column - Input
            with gr.Column(scale=1):
                image_input = gr.Image(
                    type="pil",
                    label="📸 Upload Skin Photo",
                    sources=["upload", "camera"],
                    height=300
                )
                
                show_heatmap = gr.Checkbox(
                    label="🔍 Show AI Explanation (Heatmap)",
                    value=True
                )
                
                analyze_btn = gr.Button(
                    "🔬 Analyze",
                    variant="primary",
                    size="lg"
                )
                
                gr.Markdown(
                    """
                    ### 📋 Photo Tips:
                    - Use good lighting
                    - Keep camera steady
                    - Focus on the affected area
                    - Include some surrounding skin
                    """
                )
            
            # Right column - Output
            with gr.Column(scale=1):
                predictions_output = gr.Label(
                    label="📊 Condition Probabilities",
                    num_top_classes=5
                )
                
                heatmap_output = gr.Image(
                    label="🔍 AI Focus Area (Grad-CAM)",
                    height=200
                )
                
                advice_output = gr.Markdown(
                    label="💡 Analysis & Advice"
                )
        
        # Example images
        gr.Markdown("### 📷 Example Images")
        gr.Examples(
            examples=[
                ["data/sample_images/sample1.jpg"],
                ["data/sample_images/sample2.jpg"],
            ] if Path("data/sample_images").exists() else [],
            inputs=image_input,
            outputs=[predictions_output, heatmap_output, advice_output],
            fn=analyze_skin,
            cache_examples=False
        )
        
        # Footer
        gr.Markdown(
            """
            ---
            ### ℹ️ About
            
            **Skin-AI** uses EfficientNet-B4 trained on the HAM10000 dataset to detect 
            common skin conditions. It runs entirely on your local machine — your images 
            are never uploaded to any server.
            
            **Detected Conditions:**
            Melanocytic Nevi, Melanoma, Benign Keratosis, Basal Cell Carcinoma, 
            Actinic Keratosis, Vascular Lesions, Dermatofibroma
            
            [GitHub](https://github.com/suraj-suryn/Skin-AI) | 
            Made with ❤️ by Suraj Suryn
            """
        )
        
        # Event handlers
        analyze_btn.click(
            fn=analyze_skin,
            inputs=[image_input, show_heatmap],
            outputs=[predictions_output, heatmap_output, advice_output]
        )
        
        image_input.change(
            fn=analyze_skin,
            inputs=[image_input, show_heatmap],
            outputs=[predictions_output, heatmap_output, advice_output]
        )
    
    return app


def main():
    """Main entry point."""
    print("\n" + "="*50)
    print("🔬 Skin-AI: Skin Condition Detector")
    print("="*50 + "\n")
    
    app = create_interface()
    
    print(f"🌐 Starting server on http://{settings.HOST}:{settings.PORT}")
    print(f"📱 For mobile access, use: http://<your-pc-ip>:{settings.PORT}")
    print("\n⚠️ Remember: This is for educational purposes only!\n")
    
    app.launch(
        server_name=settings.HOST,
        server_port=settings.PORT,
        share=settings.SHARE,
        show_error=True
    )


if __name__ == "__main__":
    main()
