"""Score one image with a trained checkpoint."""
from pathlib import Path

from pneumonia.cli import DEFAULT_MODEL, load_model, parser, run
from pneumonia.dataset_loader import CLASSES, classify
from pneumonia.preprocessing import preprocess_image


def predict_image(img_path, model=None):
    if model is None:
        model = load_model(DEFAULT_MODEL)
    score = float(model(preprocess_image(img_path), training=False)[0, 0])
    return CLASSES[int(classify(score))], score


def check_prediction(img_path, model=None):
    label, score = predict_image(img_path, model)
    print(f"Predicted label: {label}\nPNEUMONIA score: {score:.6f}")
    folder = Path(img_path).parent.name.upper()
    if folder in CLASSES:
        print(f"Folder label: {folder} (match: {label == folder})")


def main():
    args = parser(__doc__, single=True).parse_args()
    check_prediction(args.image, load_model(args.model))


if __name__ == "__main__":
    run(main)
