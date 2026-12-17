"""Image preprocessing pipeline aligned with MNIST digit formatting."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from src.config import IMAGE_SIZE, TARGET_DIGIT_BOX

PolarityMode = Literal["auto", "light_bg", "dark_bg"]


def _to_uint8_grayscale(image: np.ndarray) -> np.ndarray:
    """Validate an image array and convert it to 2D uint8 grayscale."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Input image must be a NumPy ndarray.")
    if image.size == 0:
        raise ValueError("Input image is empty.")
    if image.ndim not in (2, 3):
        raise ValueError(
            f"Expected a 2D grayscale or 3D color image, got shape {image.shape}."
        )

    arr = image
    if np.issubdtype(arr.dtype, np.floating):
        if arr.max() <= 1.0 and arr.min() >= 0.0:
            arr = (arr * 255.0).round()
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return arr

    channels = arr.shape[2]
    if channels == 1:
        return arr[:, :, 0]
    if channels == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if channels == 4:
        # Composite transparent regions onto a white background before converting.
        rgb = arr[:, :, :3].astype(np.float32)
        alpha = (arr[:, :, 3:4].astype(np.float32)) / 255.0
        composited = rgb * alpha + 255.0 * (1.0 - alpha)
        return cv2.cvtColor(composited.astype(np.uint8), cv2.COLOR_RGB2GRAY)

    raise ValueError(
        f"Unsupported channel count ({channels}); expected 1, 3, or 4 channels."
    )


def _binarize_digit(gray: np.ndarray, mode: PolarityMode) -> np.ndarray:
    """Binarize a grayscale image so the digit is white on a black background."""
    if int(gray.max()) == int(gray.min()):
        raise ValueError("No digit detected. Upload a clearer image.")

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    if mode == "auto":
        border_pixels = np.concatenate(
            [blurred[0, :], blurred[-1, :], blurred[:, 0], blurred[:, -1]]
        )
        is_light_bg = float(np.median(border_pixels)) >= 127.0
    elif mode == "light_bg":
        is_light_bg = True
    elif mode == "dark_bg":
        is_light_bg = False
    else:
        raise ValueError(
            f"Invalid polarity mode '{mode}'. Use 'auto', 'light_bg', or 'dark_bg'."
        )

    thresh_flag = cv2.THRESH_BINARY_INV if is_light_bg else cv2.THRESH_BINARY
    _, binary = cv2.threshold(blurred, 0, 255, thresh_flag + cv2.THRESH_OTSU)
    return binary


def _filter_noise_components(binary: np.ndarray) -> np.ndarray:
    """Keep significant foreground components while suppressing small noise specks."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        raise ValueError("No digit detected. Upload a clearer image.")

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    min_area = max(4, int(0.05 * max_area))

    mask = np.zeros_like(binary)
    kept_any = False
    for label_idx, area in enumerate(areas, start=1):
        if int(area) >= min_area:
            mask[labels == label_idx] = 255
            kept_any = True

    if not kept_any:
        largest_label = 1 + int(np.argmax(areas))
        mask[labels == largest_label] = 255

    return mask


def _center_by_mass(canvas: np.ndarray) -> np.ndarray:
    """Shift foreground pixels so their center of mass aligns with the canvas center."""
    moments = cv2.moments(canvas)
    if moments["m00"] <= 0:
        return canvas

    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    shift_x = int(round((IMAGE_SIZE / 2.0) - cx))
    shift_y = int(round((IMAGE_SIZE / 2.0) - cy))

    if shift_x == 0 and shift_y == 0:
        return canvas

    translation = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    return cv2.warpAffine(
        canvas,
        translation,
        (IMAGE_SIZE, IMAGE_SIZE),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def preprocess_image_with_preview(
    image: np.ndarray, mode: PolarityMode = "auto"
) -> tuple[np.ndarray, np.ndarray]:
    """Preprocess an input image into an MNIST-compatible CNN tensor and preview.

    Returns:
        A tuple ``(model_input, preview_28x28)`` where ``model_input`` has shape
        ``(1, 28, 28, 1)`` with ``float32`` values in ``[0.0, 1.0]`` and
        ``preview_28x28`` is a ``(28, 28)`` ``uint8`` image.
    """
    gray = _to_uint8_grayscale(image)
    binary = _binarize_digit(gray, mode=mode)
    digit_mask = _filter_noise_components(binary)

    coords = cv2.findNonZero(digit_mask)
    if coords is None:
        raise ValueError("No digit detected. Upload a clearer image.")

    x, y, w, h = cv2.boundingRect(coords)
    digit_crop = digit_mask[y : y + h, x : x + w]

    scale = float(TARGET_DIGIT_BOX) / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(digit_crop, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    x_offset = (IMAGE_SIZE - new_w) // 2
    y_offset = (IMAGE_SIZE - new_h) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

    centered = _center_by_mass(canvas)
    normalized = centered.astype("float32") / 255.0
    return normalized.reshape(1, IMAGE_SIZE, IMAGE_SIZE, 1), centered


def preprocess_image(image: np.ndarray, mode: PolarityMode = "auto") -> np.ndarray:
    """Preprocess an image into a normalized ``(1, 28, 28, 1)`` float32 tensor."""
    tensor, _ = preprocess_image_with_preview(image, mode=mode)
    return tensor
