"""Training pipeline and CLI for the handwritten digit CNN model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_MODEL_PATH,
    DEFAULT_RANDOM_SEED,
    DEFAULT_TRAINING_HISTORY_PATH,
    DEFAULT_VALIDATION_SPLIT,
    IMAGE_SIZE,
    configure_logging,
)
from src.model import build_cnn_model


def load_mnist_dataset() -> (
    tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
):
    """Load and normalize the MNIST train and test splits."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1)
    x_test = x_test.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1)
    return (x_train, y_train), (x_test, y_test)


def save_training_history_plot(
    history: tf.keras.callbacks.History,
    output_path: Path = DEFAULT_TRAINING_HISTORY_PATH,
) -> Path:
    """Plot and save training vs validation accuracy and loss curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hist = history.history
    epochs_range = range(1, len(hist["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs_range, hist["accuracy"], marker="o", label="Train Accuracy")
    axes[0].plot(
        epochs_range, hist["val_accuracy"], marker="s", label="Validation Accuracy"
    )
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(epochs_range, hist["loss"], marker="o", label="Train Loss")
    axes[1].plot(epochs_range, hist["val_loss"], marker="s", label="Validation Loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def train_model(
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    validation_split: float = DEFAULT_VALIDATION_SPLIT,
    model_output_path: Path = DEFAULT_MODEL_PATH,
    history_plot_path: Path | None = DEFAULT_TRAINING_HISTORY_PATH,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, float]:
    """Train the CNN on MNIST, save the model, and return final metrics."""
    logger = configure_logging()
    tf.keras.utils.set_random_seed(seed)

    logger.info("Loading MNIST dataset...")
    (x_train, y_train), _ = load_mnist_dataset()

    logger.info("Building CNN model...")
    model = build_cnn_model()

    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
        ),
    ]

    logger.info(
        "Starting training (epochs=%d, batch_size=%d, val_split=%.2f, seed=%d)...",
        epochs,
        batch_size,
        validation_split,
        seed,
    )
    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=callbacks,
        verbose=1,
    )

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_output_path)
    logger.info("Model saved to %s", model_output_path)

    if history_plot_path is not None:
        saved_plot = save_training_history_plot(history, history_plot_path)
        logger.info("Training curves saved to %s", saved_plot)

    final_metrics = {
        "train_accuracy": float(history.history["accuracy"][-1]),
        "val_accuracy": float(history.history["val_accuracy"][-1]),
        "train_loss": float(history.history["loss"][-1]),
        "val_loss": float(history.history["val_loss"][-1]),
    }
    logger.info(
        "Training completed | train_acc=%.4f | val_acc=%.4f",
        final_metrics["train_accuracy"],
        final_metrics["val_accuracy"],
    )
    return final_metrics


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for model training."""
    parser = argparse.ArgumentParser(
        description="Train the Handwritten Digit Recognition CNN on MNIST."
    )
    parser.add_argument(
        "--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of training epochs."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Mini-batch size for training.",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=DEFAULT_VALIDATION_SPLIT,
        help="Fraction of training data used for validation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output path for the trained Keras model.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip saving training history curves.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for training."""
    args = parse_args(argv)
    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.val_split,
        model_output_path=args.output,
        history_plot_path=None if args.no_plot else DEFAULT_TRAINING_HISTORY_PATH,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
