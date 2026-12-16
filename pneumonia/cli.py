"""Shared command-line defaults for the four entry points."""
import argparse
from pathlib import Path

import tensorflow as tf

from pneumonia.dataset_loader import BATCH_SIZE
from pneumonia.preprocessing import IMG_SIZE

DEFAULT_MODEL = Path("artifacts/best.keras")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parser(description, *, single=False):
    args = argparse.ArgumentParser(description=description)
    args.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    if single:
        args.add_argument("--image", type=Path, required=True)
    else:
        args.add_argument("--data-dir", type=Path, default=Path("chest_xray"))
        args.add_argument("--batch-size", type=positive, default=BATCH_SIZE)
    return args


def load_model(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}. Run train.py or supply --model.")
    model = tf.keras.models.load_model(path, compile=False)
    if model.input_shape[1:] != (IMG_SIZE, IMG_SIZE, 3) or model.output_shape[1:] != (1,):
        raise ValueError(f"Expected a {IMG_SIZE}x{IMG_SIZE} RGB binary classifier")
    return model


def run(main):
    try:
        main()
    except (OSError, ValueError, tf.errors.OpError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
