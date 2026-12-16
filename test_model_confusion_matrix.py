"""Evaluate the fixed classifier once on the unshuffled test split."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss, classification_report, confusion_matrix, ConfusionMatrixDisplay

from pneumonia.cli import load_model, parser, run
from pneumonia.dataset_loader import CLASSES, THRESHOLD, classify, load_split


def evaluate(labels, scores):
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores).reshape(-1)
    if len(labels) != len(scores) or set(labels) != {0, 1}:
        raise ValueError("Expected aligned scores and both binary labels")
    predicted = classify(scores)
    report = classification_report(labels, predicted, labels=[0, 1], target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    return {"class_order": list(CLASSES), "threshold": THRESHOLD,
            "confusion_matrix": matrix.tolist(), "report": report}


def main():
    p = parser(__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--show", action="store_true")
    args = p.parse_args()
    model = load_model(args.model)
    data = load_split(args.data_dir / "test", args.batch_size)
    # Index batches directly to keep predictions and labels paired, including the last batch.
    scores, labels = [], []
    for index in range(len(data)):
        images, targets = data[index]
        scores.extend(model(images, training=False).numpy().ravel())
        labels.extend(targets)
    result = evaluate(labels, scores)
    result["model"] = args.model.name
    result["loss"] = float(log_loss(labels, scores))
    output = json.dumps(result, indent=2, allow_nan=False)
    print(output)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(output + "\n", encoding="utf-8")

    import matplotlib.pyplot as plt
    display = ConfusionMatrixDisplay(np.array(result["confusion_matrix"]), display_labels=CLASSES)
    display.plot(cmap="Blues", values_format="d", colorbar=False)
    display.ax_.set_title("Chest X-ray classification · test split")
    display.figure_.tight_layout()
    display.figure_.savefig(args.output_dir / "confusion_matrix.png", dpi=150)
    if args.show:
        plt.show()
    plt.close(display.figure_)


if __name__ == "__main__":
    run(main)
