"""Model evaluation pipeline, metrics export, and confusion matrix plotting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from src.config import (
    DEFAULT_CLASSIFICATION_REPORT_PATH,
    DEFAULT_CONFUSION_MATRIX_PATH,
    DEFAULT_METRICS_REPORT_PATH,
    DEFAULT_MODEL_PATH,
    NUM_CLASSES,
    OUTPUTS_DIR,
    REPORTS_DIR,
    configure_logging,
)
from src.model import load_trained_model
from src.train import load_mnist_dataset


def save_confusion_matrix_plot(
    cm: np.ndarray, output_path: Path = DEFAULT_CONFUSION_MATRIX_PATH
) -> Path:
    """Save a formatted confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 7.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar_kws={"label": "Sample Count"},
        xticklabels=[str(i) for i in range(NUM_CLASSES)],
        yticklabels=[str(i) for i in range(NUM_CLASSES)],
    )
    plt.title("MNIST Test Set Confusion Matrix", fontsize=14, pad=12)
    plt.xlabel("Predicted Label", fontsize=11)
    plt.ylabel("Actual Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def evaluate_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    outputs_dir: Path = OUTPUTS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Evaluate a trained CNN model on the MNIST test set and save artifacts."""
    logger = configure_logging()

    logger.info("Loading MNIST test dataset...")
    _, (x_test, y_test) = load_mnist_dataset()

    logger.info("Loading model from %s...", model_path)
    model = load_trained_model(model_path)

    logger.info("Running model evaluation on %d test samples...", len(y_test))
    loss, accuracy = model.evaluate(x_test, y_test, verbose=1)

    y_pred_prob = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)

    report_text = classification_report(y_test, y_pred, digits=4)
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    outputs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    cm_path = save_confusion_matrix_plot(
        cm, outputs_dir / DEFAULT_CONFUSION_MATRIX_PATH.name
    )

    metrics_payload: dict[str, Any] = {
        "model_path": str(model_path),
        "test_samples": int(len(y_test)),
        "test_loss": round(float(loss), 6),
        "test_accuracy": round(float(accuracy), 6),
        "test_accuracy_pct": round(float(accuracy) * 100.0, 4),
        "classification_report": report_dict,
    }

    metrics_json_path = reports_dir / DEFAULT_METRICS_REPORT_PATH.name
    metrics_json_path.write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    report_txt_path = reports_dir / DEFAULT_CLASSIFICATION_REPORT_PATH.name
    report_txt_path.write_text(
        f"Test Loss: {loss:.4f}\n"
        f"Test Accuracy: {accuracy * 100:.2f}%\n\n"
        f"CLASSIFICATION REPORT\n{report_text}",
        encoding="utf-8",
    )

    logger.info("Test Loss: %.4f | Test Accuracy: %.2f%%", loss, accuracy * 100.0)
    logger.info("Confusion matrix saved to %s", cm_path)
    logger.info("Evaluation reports saved to %s", reports_dir)

    print("\nMODEL EVALUATION RESULTS")
    print("------------------------")
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print("\nCLASSIFICATION REPORT")
    print(report_text)

    return metrics_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for model evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Handwritten Digit Recognition model on MNIST."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the saved Keras model file.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=OUTPUTS_DIR,
        help="Directory for evaluation plots.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=REPORTS_DIR,
        help="Directory for JSON/text evaluation reports.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for evaluation."""
    args = parse_args(argv)
    evaluate_model(
        model_path=args.model_path,
        outputs_dir=args.outputs_dir,
        reports_dir=args.reports_dir,
    )


if __name__ == "__main__":
    main()
