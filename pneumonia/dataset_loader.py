"""Directory iterators with explicit labels and training-only augmentation."""
from pathlib import Path

import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from pneumonia.preprocessing import IMG_SIZE, custom_preprocess

CLASSES = ("NORMAL", "PNEUMONIA")
BATCH_SIZE = 16


def load_split(directory, batch_size=BATCH_SIZE, *, training=False, seed=42):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing split: {directory}")
    folders = {p.name for p in directory.iterdir() if p.is_dir() and not p.name.startswith(".")}
    if folders != set(CLASSES):
        raise ValueError(f"Expected {CLASSES} in {directory}, found {sorted(folders)}")
    augmentation = dict(rotation_range=10, zoom_range=0.2, horizontal_flip=True) if training else {}
    loader = ImageDataGenerator(preprocessing_function=custom_preprocess, **augmentation)
    data = loader.flow_from_directory(
        str(directory), classes=list(CLASSES), class_mode="binary",
        color_mode="rgb", target_size=(IMG_SIZE, IMG_SIZE), interpolation="nearest",
        batch_size=batch_size, shuffle=training, seed=seed,
    )
    if data.class_indices != dict(zip(CLASSES, (0, 1))) or set(data.classes) != {0, 1}:
        raise ValueError(f"Expected readable image filenames for both classes in {directory}")
    print(directory.name, dict(zip(CLASSES, np.bincount(data.classes).tolist())))
    return data


def load_data(train_dir, val_dir, batch_size=BATCH_SIZE, seed=42):
    return (load_split(train_dir, batch_size, training=True, seed=seed),
            load_split(val_dir, batch_size, seed=seed))

THRESHOLD = 0.5


def classify(scores):
    scores = np.asarray(scores)
    if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
        raise ValueError("Expected finite sigmoid scores between 0 and 1")
    return (scores > THRESHOLD).astype(int)
