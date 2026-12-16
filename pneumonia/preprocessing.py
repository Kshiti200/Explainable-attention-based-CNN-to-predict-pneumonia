"""One pixel contract for the directory loader and single-image commands."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

IMG_SIZE = 224


def apply_clahe(img):
    """Accept RGB pixels in [0, 255], including Keras float32 batches."""
    if img.ndim != 3 or img.shape[-1] != 3 or not np.isfinite(img).all():
        raise ValueError("Expected a finite RGB image")
    rgb = np.clip(img, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2RGB)


def custom_preprocess(img):
    return apply_clahe(img).astype(np.float32) / 255.0


def load_rgb(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.NEAREST)
            return np.array(rgb)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Cannot decode image: {path}") from exc


def preprocess_image(path):
    return custom_preprocess(load_rgb(path))[None, ...]
