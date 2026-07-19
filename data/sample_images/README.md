# Sample Images

Place sample skin images here for testing.

## Recommended Test Images

1. Download test images from:
   - ISIC Archive: https://www.isic-archive.com/
   - DermNet: https://dermnetnz.org/image-library

2. Or use your own photos (with good lighting)

## Usage

```python
from PIL import Image
from inference.predictor import SkinPredictor
from config.settings import Settings

settings = Settings()
predictor = SkinPredictor(settings)

image = Image.open("data/sample_images/your_image.jpg")
predictions = predictor.predict(image)
print(predictions)
```
