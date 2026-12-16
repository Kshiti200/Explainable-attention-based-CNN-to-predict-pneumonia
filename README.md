# Chest X-ray classification with channel attention and Grad-CAM

An undergraduate computer vision project exploring two questions. How well can a small convolutional network separate chest X-rays labelled **NORMAL** and **PNEUMONIA**? Which regions contribute to its pneumonia score?

**Educational use only. This model is not intended for clinical diagnosis, screening or treatment decisions.**

## Test results

The original CNN was trained from scratch for **one epoch** with the corrected input pipeline. It classified **530 of 624 test images correctly (84.94%)**. At the fixed threshold of 0.5, it missed 15 pneumonia-labelled images and flagged 79 normal images. The difference in recall between the two classes is the main limitation of this run.

| Label | Images | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| NORMAL | 234 | 91.18% | 66.24% | 76.73% |
| PNEUMONIA | 390 | 82.60% | 96.15% | 88.86% |
| Macro average | 624 | 86.89% | 81.20% | 82.80% |

![Test confusion matrix. True normal row 155 normal, 79 pneumonia. True pneumonia row 15 normal, 375 pneumonia.](results/baseline.png)

[Full evaluation JSON](results/baseline.json) · [Evaluation script](test_model_confusion_matrix.py)

This is a new baseline from the reproducibility update. It does not reproduce an earlier checkpoint. The run used Python 3.12 on a Windows CPU, TensorFlow 2.18.1, seed 42, batch size 16 and Adam with a learning rate of 0.001. The training loss was 0.2947 and validation loss was 0.6993. The checkpoint SHA-256 was `a3837c45752e163c62da23d2817c664ec97ee00814608e78185fafd9f60490e1`. Weights remain local.

## Repository layout

| Path | Purpose |
| --- | --- |
| [pneumonia/](pneumonia/) | CNN architecture, image preprocessing, dataset loaders, Grad-CAM and shared command-line options |
| [tests/](tests/) | Offline tests for inputs, class mapping, augmentation, metrics and heatmaps |
| [results/](results/) | Published one-epoch evaluation and confusion matrix |
| [train.py](train.py) · [test_model_confusion_matrix.py](test_model_confusion_matrix.py) | Train a checkpoint and evaluate it on the test split |
| [predict_single_image.py](predict_single_image.py) · [gradcam_single_image.py](gradcam_single_image.py) | Score one image or export an overlay |
| `chest_xray/` · `artifacts/` | Local dataset and generated files, excluded from Git |

Run the commands below from the repository root. New runs write to `artifacts/` by default, keeping the published baseline separate.

## How it works

The update keeps the [original architecture](pneumonia/attention_model.py) and its 11,170,185 parameters. It standardises preprocessing, makes the experiments configurable and adds evaluation checks.

```mermaid
flowchart TD
    A["RGB image • 224 × 224"] --> B["Training only • rotation, zoom, horizontal flip"]
    A -->|Validation, test and inference| C["Grayscale CLAHE → 3 channels → scale to 0–1"]
    B --> C
    C --> D["3×3 Conv 32 + ReLU → MaxPool • 111 × 111 × 32"]
    D --> E["3×3 Conv 64 + ReLU → MaxPool • 54 × 54 × 64"]
    E --> F["Global average pooling"]
    E --> G["Global max pooling"]
    F --> H["Shared dense layers • 64 → 8 → 64 per branch"]
    G --> H
    H --> I["Add branch outputs → sigmoid"]
    I --> J["Multiply channel weights by feature maps"]
    E --> J
    J --> K["3×3 Conv 128 + ReLU • 52 × 52 × 128"]
    K --> L["MaxPool → Flatten → Dense 128 ReLU → Dropout 0.3"]
    L --> M["Sigmoid • pneumonia score"]
    K -.-> N["Grad-CAM • positive score attribution"]
    M -.-> N
```

- **CLAHE** (contrast limited adaptive histogram equalisation) adjusts local grayscale contrast with an 8 × 8 tile grid and clip limit 2.0. The loader resizes RGB images using nearest-neighbour interpolation. It keeps pixels on the 0–255 scale through enhancement, replicates the grayscale channel three times and divides by 255 once.
- **Channel attention** uses the channel branch of the Convolutional Block Attention Module (CBAM). Two pooled summaries pass through the same dense layers. Their sum produces one sigmoid gate per channel. This implementation omits CBAM’s spatial branch.
- **Grad-CAM** averages gradients of the pneumonia score over the final convolution’s spatial dimensions, weights the feature maps, then keeps positive contributions. It always targets the pneumonia score, even for a normal prediction. A zero map leaves the resized image unchanged. A highlighted region cannot establish disease location or causality.

## Prepare the data

Download [Chest X-Ray Images (Pneumonia) on Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) and follow its terms. Extract a single copy. Point `--data-dir` to the directory containing these three folders directly. Keep images and model files outside version control.

```text
chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

| Supplied split | NORMAL (0) | PNEUMONIA (1) | Total |
| --- | ---: | ---: | ---: |
| Train | 1,341 | 3,875 | 5,216 |
| Validation | 8 | 8 | 16 |
| Test | 234 | 390 | 624 |

The baseline used the supplied JPEG files without resplitting. A SHA-256 check found no byte-identical images across splits. Within the training and test splits there were 5,190 and 618 unique file hashes respectively. The reported metrics count each supplied file. Hashes cannot establish patient independence.

## Reproduce the baseline

Use Python 3.12 from the repository root. On Windows activate with `.venv\\Scripts\\Activate.ps1` instead of the second command.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

The tests use generated images, require no downloads after installation and run in [GitHub Actions](.github/workflows/ci.yml).

```bash
python train.py --data-dir chest_xray --epochs 1 --batch-size 16 --learning-rate 0.001 --seed 42 --model artifacts/best.keras
python test_model_confusion_matrix.py --data-dir chest_xray --model artifacts/best.keras --output-dir artifacts
```

The recorded run set `TF_NUM_INTRAOP_THREADS=8` and `TF_NUM_INTEROP_THREADS=2`. Seeds cover Python, NumPy, TensorFlow and the directory iterators. Deterministic TensorFlow operations are enabled during training. Hardware and library differences can still affect results.

- **Training** defaults to a maximum of 10 epochs. Only training data is shuffled and augmented (±10° rotation, 20% zoom range and horizontal flips). The lowest validation loss selects the full checkpoint. Early stopping defaults to three epochs without improvement. Use `--patience` to change it. Each run replaces the selected model and adjacent CSV history, so use a separate path per experiment.
- **Evaluation** uses both classes in fixed order. It pairs each unshuffled batch with its labels, including any final partial batch. A score strictly above 0.5 predicts PNEUMONIA. The script writes `metrics.json` and `confusion_matrix.png` under the output directory. Rows are true classes and columns are predictions. Undefined precision or recall is set to zero.
- **Inference** accepts a local image path. The printed score always refers to PNEUMONIA and is uncalibrated. If a parent folder is a class name, its label is displayed for comparison. Replace the example filenames if needed.

```bash
python predict_single_image.py --model artifacts/best.keras --image chest_xray/test/NORMAL/IM-0001-0001.jpeg
python gradcam_single_image.py --model artifacts/best.keras --image chest_xray/test/PNEUMONIA/person1_virus_11.jpeg --output artifacts/overlay.png
```

Use `--show` for interactive plots, `--layer` to select a specific convolution or `--help` for command options. Compatible legacy `.h5` models can be supplied explicitly. Retrain for comparisons because the old preprocessing differed between scripts.

## Limitations

Validation contains only 16 images, so checkpoint selection is sensitive to individual examples. One training run cannot establish stability or isolate the effects of attention and CLAHE. The classes are imbalanced, and the test set comes from the same dataset. External validation, patient-level split verification and controlled comparisons remain open work.
