"""Save a Grad-CAM overlay for one image."""
from pathlib import Path

import cv2

from pneumonia.cli import DEFAULT_MODEL, load_model, parser, run
from pneumonia.gradcam import grad_cam, overlay_gradcam
from pneumonia.preprocessing import preprocess_image


def generate_gradcam(img_path, last_conv_layer_name=None, model=None):
    if model is None:
        model = load_model(DEFAULT_MODEL)
    return grad_cam(model, preprocess_image(img_path), last_conv_layer_name)


def main():
    p = parser(__doc__, single=True)
    p.add_argument("--layer", help="Conv2D name (default: final convolution)")
    p.add_argument("--output", type=Path, default=Path("artifacts/gradcam_output.png"))
    p.add_argument("--show", action="store_true")
    args = p.parse_args()
    if args.image.resolve() == args.output.resolve() or args.output.suffix.lower() != ".png":
        p.error("Choose a separate .png output file")
    heatmap = generate_gradcam(args.image, args.layer, load_model(args.model))
    if not heatmap.any():
        print("No positive activation. Saving the unmodified resized image.")
    overlay = overlay_gradcam(args.image, heatmap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), overlay):
        raise OSError(f"Cannot write {args.output}")
    print(f"Saved PNEUMONIA score overlay to {args.output}")
    if args.show:
        import matplotlib.pyplot as plt
        plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.show()


if __name__ == "__main__":
    run(main)
