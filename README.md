# 🔬 Skin-AI

AI-powered skin condition detection from smartphone photos. Analyze skin concerns locally with privacy-first architecture.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![Gradio](https://img.shields.io/badge/Gradio-4.0+-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## ✨ Features

- 📸 Analyze skin conditions from photos
- 🏠 100% local inference (no cloud required)
- 📱 Mobile-friendly web interface
- 🎯 Detects 7+ common skin conditions
- 🔒 Privacy-first: images never leave your device
- 🔍 Explainable AI with Grad-CAM heatmaps

## 🎯 Supported Conditions

| Condition | Description |
|-----------|-------------|
| Melanocytic Nevi | Common moles |
| Melanoma | Skin cancer (⚠️ HIGH PRIORITY) |
| Benign Keratosis | Non-cancerous skin growths |
| Basal Cell Carcinoma | Common skin cancer |
| Actinic Keratosis | Pre-cancerous patches |
| Vascular Lesions | Blood vessel abnormalities |
| Dermatofibroma | Benign skin nodules |

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- NVIDIA GPU (optional, for faster inference)
- 4GB+ RAM

### Installation

```bash
# Clone repository
git clone https://github.com/suraj-suryn/Skin-AI.git
cd Skin-AI

# Create virtual environment
python -m venv venv

# Activate environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download model weights (first time only)
python scripts/download_model.py

# Run application
python app.py
```

### Access
Open browser: `http://localhost:7860`

## 📱 Mobile Access (Realme GT 7 / Any Phone)

1. Connect phone to same WiFi as PC
2. Find PC IP address:
   ```bash
   # Windows
   ipconfig
   # Look for IPv4 Address: 192.168.x.x
   ```
3. Open on phone browser: `http://<PC_IP>:7860`
4. Take photo → Upload → Get results!

## 🏗️ Project Structure

```
Skin-AI/
├── app.py                    # Main Gradio application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── LICENSE                   # MIT License
│
├── models/
│   ├── __init__.py
│   ├── skin_classifier.py    # Model wrapper class
│   └── weights/              # Pre-trained model weights
│
├── preprocessing/
│   ├── __init__.py
│   ├── transforms.py         # Image preprocessing
│   └── quality_check.py      # Image quality validation
│
├── inference/
│   ├── __init__.py
│   ├── predictor.py          # Inference engine
│   └── explainability.py     # Grad-CAM heatmaps
│
├── config/
│   ├── __init__.py
│   ├── settings.py           # Configuration
│   └── class_labels.json     # Condition labels
│
├── scripts/
│   ├── download_model.py     # Download pre-trained weights
│   ├── train.py              # Training script
│   └── evaluate.py           # Model evaluation
│
├── notebooks/
│   └── train_model.ipynb     # Training notebook (Colab)
│
├── data/
│   └── sample_images/        # Test images
│
└── tests/
    └── test_inference.py     # Unit tests
```

## 🔧 Configuration

Edit `config/settings.py` to customize:

```python
# Model settings
MODEL_NAME = "efficientnet_b4"
NUM_CLASSES = 7
IMAGE_SIZE = 384

# Inference settings
CONFIDENCE_THRESHOLD = 0.3
TOP_K_RESULTS = 3

# Server settings
HOST = "0.0.0.0"
PORT = 7860
```

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| Dataset | HAM10000 |
| Architecture | EfficientNet-B4 |
| Top-1 Accuracy | ~82% |
| Top-3 Accuracy | ~95% |
| Inference Time | <1s (GPU) / ~3s (CPU) |

## ⚠️ Important Disclaimer

**This tool is for EDUCATIONAL and INFORMATIONAL purposes only.**

- ❌ NOT a substitute for professional medical advice
- ❌ NOT FDA/CE approved for clinical use
- ❌ Should NOT be used for self-diagnosis
- ✅ Always consult a dermatologist for skin concerns
- ✅ Use as a guide to decide if you should see a doctor

## 🛠️ Development

### Training Your Own Model

1. Download HAM10000 dataset from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
2. Open `notebooks/train_model.ipynb` in Google Colab
3. Follow the training steps
4. Download trained weights to `models/weights/`

### Running Tests

```bash
pytest tests/ -v
```

## 📱 Deployment Options

| Option | Complexity | Best For |
|--------|------------|----------|
| Local PC | Easy | Personal use |
| Home WiFi | Easy | Family access |
| Tailscale | Medium | Remote access |
| Cloudflare Tunnel | Medium | Public access |
| Docker | Medium | Reproducibility |

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/amazing-feature`
3. Commit changes: `git commit -m 'Add amazing feature'`
4. Push to branch: `git push origin feature/amazing-feature`
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file.

## 🙏 Acknowledgments

- [HAM10000 Dataset](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
- [ISIC Archive](https://www.isic-archive.com/)
- [timm Library](https://github.com/huggingface/pytorch-image-models)
- [Gradio](https://gradio.app/)

## 📞 Contact

Suraj Suryn - [@suraj-suryn](https://github.com/suraj-suryn)

Project Link: [https://github.com/suraj-suryn/Skin-AI](https://github.com/suraj-suryn/Skin-AI)

---

**⭐ If this project helped you, please give it a star!**
