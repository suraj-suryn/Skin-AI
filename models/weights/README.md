# Model Weights

## Option 1: Train Your Own Model

1. Download HAM10000 dataset from Kaggle:
   https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

2. Open `notebooks/train_model.ipynb` in Google Colab

3. Follow the training steps

4. Download the trained `skin_model.pth` to this folder

## Option 2: Download Pre-trained Weights

If pre-trained weights are available, run:
```bash
python scripts/download_model.py
```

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
