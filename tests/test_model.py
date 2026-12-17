"""Unit tests for CNN model construction, loading, and inference."""

from __future__ import annotations

import unittest

import numpy as np

from src.config import DEFAULT_MODEL_PATH
from src.model import build_cnn_model, load_trained_model, predict_digit


class TestDigitModel(unittest.TestCase):
    """Tests covering model architecture, inference contract, and saved weights."""

    def test_build_cnn_model_contract(self) -> None:
        model = build_cnn_model()
        self.assertEqual(model.input_shape, (None, 28, 28, 1))
        self.assertEqual(model.output_shape, (None, 10))

        dummy = np.zeros((1, 28, 28, 1), dtype=np.float32)
        digit, confidence, probs = predict_digit(model, dummy)
        self.assertIn(digit, range(10))
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 100.0)
        self.assertEqual(probs.shape, (10,))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)

    def test_missing_model_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_trained_model("models/does_not_exist.keras")

    @unittest.skipUnless(
        DEFAULT_MODEL_PATH.is_file(),
        "Trained model artifact not present on disk.",
    )
    def test_saved_model_inference(self) -> None:
        model = load_trained_model(DEFAULT_MODEL_PATH)
        dummy = np.zeros((1, 28, 28, 1), dtype=np.float32)
        digit, confidence, probs = predict_digit(model, dummy)
        self.assertIn(digit, range(10))
        self.assertEqual(probs.shape, (10,))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=4)
        self.assertGreater(confidence, 0.0)


if __name__ == "__main__":
    unittest.main()
