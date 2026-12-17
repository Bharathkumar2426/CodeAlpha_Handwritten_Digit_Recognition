"""Unit tests for the image preprocessing pipeline."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from preprocess_image import preprocess_image, preprocess_image_with_preview


def _draw_sample_seven(dark_background: bool = False) -> np.ndarray:
    """Create a synthetic RGB image containing a handwritten-like digit 7."""
    bg = 0 if dark_background else 255
    fg = (255, 255, 255) if dark_background else (0, 0, 0)
    image = np.full((200, 200, 3), bg, dtype=np.uint8)
    cv2.line(image, (60, 40), (140, 40), fg, 8)
    cv2.line(image, (140, 40), (70, 160), fg, 8)
    return image


class TestImagePreprocessing(unittest.TestCase):
    """Tests covering shape, normalization, polarity handling, and edge cases."""

    def test_output_shape_and_dtype(self) -> None:
        image = _draw_sample_seven()
        result = preprocess_image(image)
        self.assertEqual(result.shape, (1, 28, 28, 1))
        self.assertEqual(result.dtype, np.float32)

    def test_pixel_range(self) -> None:
        image = _draw_sample_seven()
        result = preprocess_image(image)
        self.assertGreaterEqual(float(result.min()), 0.0)
        self.assertLessEqual(float(result.max()), 1.0)
        self.assertGreater(float(result.max()), 0.5)

    def test_preview_matches_tensor(self) -> None:
        image = _draw_sample_seven()
        tensor, preview = preprocess_image_with_preview(image)
        self.assertEqual(preview.shape, (28, 28))
        self.assertEqual(preview.dtype, np.uint8)
        np.testing.assert_allclose(
            tensor[0, :, :, 0], preview.astype("float32") / 255.0
        )

    def test_supports_grayscale_and_rgba_inputs(self) -> None:
        rgb = _draw_sample_seven()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rgba = cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)

        self.assertEqual(preprocess_image(gray).shape, (1, 28, 28, 1))
        self.assertEqual(preprocess_image(rgba).shape, (1, 28, 28, 1))

    def test_supports_dark_background_auto_detection(self) -> None:
        dark_bg_img = _draw_sample_seven(dark_background=True)
        tensor = preprocess_image(dark_bg_img, mode="auto")
        # Background corners must remain near 0 while digit foreground is bright.
        self.assertEqual(float(tensor[0, 0, 0, 0]), 0.0)
        self.assertGreater(float(tensor.max()), 0.5)

    def test_noise_speck_is_filtered_out(self) -> None:
        image = _draw_sample_seven()
        # Add a tiny 2x2 speck far in the top-left corner.
        image[5:7, 5:7] = 0
        tensor = preprocess_image(image)
        self.assertEqual(float(tensor[0, 0, 0, 0]), 0.0)

    def test_blank_white_and_black_images_raise(self) -> None:
        blank_white = np.full((200, 200, 3), 255, dtype=np.uint8)
        blank_black = np.zeros((200, 200, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            preprocess_image(blank_white)
        with self.assertRaises(ValueError):
            preprocess_image(blank_black)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            preprocess_image(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            preprocess_image(np.array([], dtype=np.uint8))
        with self.assertRaises(ValueError):
            preprocess_image(np.zeros((28, 28, 2), dtype=np.uint8))
        with self.assertRaises(ValueError):
            preprocess_image(_draw_sample_seven(), mode="invalid")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
