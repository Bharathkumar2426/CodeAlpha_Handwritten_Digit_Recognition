"""Centralized configuration, paths, and logging setup."""

from __future__ import annotations

import logging
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

DEFAULT_MODEL_PATH: Path = MODELS_DIR / "handwritten_digit_model.keras"
DEFAULT_CONFUSION_MATRIX_PATH: Path = OUTPUTS_DIR / "confusion_matrix.png"
DEFAULT_TRAINING_HISTORY_PATH: Path = OUTPUTS_DIR / "training_history.png"
DEFAULT_METRICS_REPORT_PATH: Path = REPORTS_DIR / "evaluation_metrics.json"
DEFAULT_CLASSIFICATION_REPORT_PATH: Path = REPORTS_DIR / "classification_report.txt"

IMAGE_SIZE: int = 28
TARGET_DIGIT_BOX: int = 20
NUM_CLASSES: int = 10

DEFAULT_EPOCHS: int = 5
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_VALIDATION_SPLIT: float = 0.1
DEFAULT_RANDOM_SEED: int = 42


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logging with a consistent timestamped format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("digit_recognition")
