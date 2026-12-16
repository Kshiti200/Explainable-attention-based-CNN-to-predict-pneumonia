"""Train the original attention CNN and save the lowest validation loss."""
import math

import tensorflow as tf

from pneumonia.attention_model import build_model
from pneumonia.cli import parser, positive, run
from pneumonia.dataset_loader import load_data


def main():
    p = parser(__doc__)
    p.add_argument("--epochs", type=positive, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--patience", type=positive, default=3)
    args = p.parse_args()
    if not 0 <= args.seed < 2**31 or not 0 < args.learning_rate < math.inf:
        p.error("Use a nonnegative 31-bit seed and a finite positive learning rate")
    if args.model.suffix not in {".keras", ".h5"}:
        p.error("--model must end in .keras or .h5")

    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    train, val = load_data(args.data_dir / "train", args.data_dir / "val",
                           args.batch_size, args.seed)
    model = build_model(learning_rate=args.learning_rate)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(args.model), monitor="val_loss",
                                           save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                         restore_best_weights=True),
        tf.keras.callbacks.CSVLogger(str(args.model.with_suffix(".csv"))),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
    model.fit(train, validation_data=val, epochs=args.epochs, callbacks=callbacks, verbose=2)


if __name__ == "__main__":
    run(main)
