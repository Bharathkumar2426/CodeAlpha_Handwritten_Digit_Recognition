"""CNN architecture definition, loading, and inference helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import DEFAULT_MODEL_PATH, IMAGE_SIZE, NUM_CLASSES


def build_cnn_model(
    input_shape: tuple[int, int, int] = (IMAGE_SIZE, IMAGE_SIZE, 1),
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = 0.3,
) -> tf.keras.Model:
    """Build and compile the MNIST CNN classifier."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape, name="input_image"),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu", name="conv1"),
            tf.keras.layers.MaxPooling2D((2, 2), name="pool1"),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu", name="conv2"),
            tf.keras.layers.MaxPooling2D((2, 2), name="pool2"),
            tf.keras.layers.Flatten(name="flatten"),
            tf.keras.layers.Dense(128, activation="relu", name="dense_128"),
            tf.keras.layers.Dropout(dropout_rate, name="dropout"),
            tf.keras.layers.Dense(num_classes, activation="softmax", name="output"),
        ],
        name="mnist_cnn",
    )

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_trained_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> tf.keras.Model:
    """Load a saved Keras digit recognition model from disk."""
    resolved = Path(model_path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Trained model not found at '{resolved}'. "
            "Run 'python train_model.py' to train and save the model first."
        )
    return tf.keras.models.load_model(resolved)


def predict_digit(
    model: tf.keras.Model, processed_image: np.ndarray
) -> tuple[int, float, np.ndarray]:
    """Run inference on a preprocessed ``(1, 28, 28, 1)`` tensor.

    Returns:
        Tuple of ``(predicted_digit, confidence_percentage, probabilities_1d)``.
    """
    probabilities = model.predict(processed_image, verbose=0)[0]
    predicted_digit = int(np.argmax(probabilities))
    confidence = float(np.max(probabilities)) * 100.0
    return predicted_digit, confidence, probabilities
