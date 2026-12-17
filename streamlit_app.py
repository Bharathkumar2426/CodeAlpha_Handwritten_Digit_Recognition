"""Streamlit web application for Handwritten Digit Recognition."""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

from components.draw_canvas import draw_canvas
from src.config import (
    DEFAULT_CLASSIFICATION_REPORT_PATH,
    DEFAULT_CONFUSION_MATRIX_PATH,
    DEFAULT_METRICS_REPORT_PATH,
    DEFAULT_MODEL_PATH,
)
from src.model import load_trained_model, predict_digit
from src.preprocessing import PolarityMode, preprocess_image_with_preview

st.set_page_config(
    page_title="Numeral — Handwritten Digit Recognition",
    page_icon="🔢",
    layout="wide",
)


@st.cache_resource
def get_cached_model():
    """Load and cache the trained Keras CNN model."""
    return load_trained_model(DEFAULT_MODEL_PATH)


def _decode_data_url(data_url: str) -> np.ndarray:
    """Decode a base64 PNG data URL from the whiteboard into an RGB/RGBA ndarray."""
    _, b64_part = data_url.split(",", 1) if "," in data_url else ("", data_url)
    image_bytes = base64.b64decode(b64_part)
    pil_img = Image.open(io.BytesIO(image_bytes))
    return np.array(pil_img)


def _generate_sample_digit(digit: int, size: int = 196) -> np.ndarray:
    """Render a clean sample digit on a white background for quick testing."""
    canvas = np.full((size, size), 255, dtype=np.uint8)
    text = str(digit)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 4.5
    thickness = 12
    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
    org_x = (size - text_w) // 2
    org_y = (size + text_h) // 2
    cv2.putText(canvas, text, (org_x, org_y), font, font_scale, (0,), thickness, cv2.LINE_AA)
    return canvas


def _run_inference(image_array: np.ndarray, polarity_mode: PolarityMode) -> None:
    """Preprocess an image, run CNN inference, and render results."""
    model = get_cached_model()
    start = time.perf_counter()
    processed_tensor, preview_28x28 = preprocess_image_with_preview(
        image_array, mode=polarity_mode
    )
    predicted_digit, confidence, probabilities = predict_digit(model, processed_tensor)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    col_pred, col_preview = st.columns([1, 1])
    with col_pred:
        st.metric(label="Predicted Digit", value=str(predicted_digit))
        st.metric(label="Confidence", value=f"{confidence:.2f}%")
        st.caption(f"Inference time: {elapsed_ms:.1f} ms")
    with col_preview:
        st.caption("Preprocessed 28 × 28 × 1 Model Input")
        st.image(preview_28x28, width=168, clamp=True)

    prob_df = pd.DataFrame(
        {
            "Digit": [str(i) for i in range(10)],
            "Probability (%)": [round(float(p) * 100.0, 2) for p in probabilities],
        }
    ).set_index("Digit")
    st.subheader("Class Probabilities (0–9)")
    st.bar_chart(prob_df)


def _render_predict_tab() -> None:
    """Render the interactive whiteboard, upload, and sample digit workspace."""
    input_mode = st.radio(
        "Input Mode",
        options=["Draw on Whiteboard", "Upload Image", "Quick Sample Digits"],
        horizontal=True,
    )

    col_left, col_right = st.columns([1, 1], gap="large")
    image_to_predict: np.ndarray | None = None
    polarity_mode: PolarityMode = "auto"

    with col_left:
        if input_mode == "Draw on Whiteboard":
            st.subheader("1. Draw a Digit (0–9)")
            stroke_width = st.slider("Brush Thickness", min_value=8, max_value=28, value=16)
            data_url = draw_canvas(stroke_width=stroke_width, canvas_size=280, key="whiteboard")
            polarity_mode = "light_bg"
            if data_url:
                image_to_predict = _decode_data_url(data_url)

        elif input_mode == "Upload Image":
            st.subheader("1. Upload a Digit Image")
            polarity_label = st.radio(
                "Image Polarity",
                options=["Auto", "Light background (dark ink)", "Dark background (light ink)"],
                horizontal=True,
            )
            polarity_map: dict[str, PolarityMode] = {
                "Auto": "auto",
                "Light background (dark ink)": "light_bg",
                "Dark background (light ink)": "dark_bg",
            }
            polarity_mode = polarity_map[polarity_label]
            uploaded_file = st.file_uploader(
                "Upload PNG, JPG, WEBP, or BMP",
                type=["png", "jpg", "jpeg", "webp", "bmp"],
            )
            if uploaded_file is not None:
                try:
                    pil_img = Image.open(uploaded_file)
                    image_to_predict = np.array(pil_img)
                    st.image(pil_img, caption="Uploaded Image", width=220)
                except UnidentifiedImageError:
                    st.error("Unsupported or corrupted image file.")

        else:
            st.subheader("1. Choose a Sample Digit")
            polarity_mode = "light_bg"
            sample_cols = st.columns(5)
            for idx in range(10):
                if sample_cols[idx % 5].button(
                    str(idx), key=f"sample_{idx}", use_container_width=True
                ):
                    st.session_state["selected_sample"] = idx

            if "selected_sample" in st.session_state:
                sample_digit = int(st.session_state["selected_sample"])
                image_to_predict = _generate_sample_digit(sample_digit)
                st.image(
                    image_to_predict,
                    caption=f"Sample Digit '{sample_digit}'",
                    width=220,
                    clamp=True,
                )

    with col_right:
        st.subheader("2. Prediction")
        if image_to_predict is None:
            if input_mode == "Draw on Whiteboard":
                st.info("Draw any digit (0–9) on the whiteboard to see the live prediction.")
            elif input_mode == "Upload Image":
                st.info("Upload an image to run inference.")
            else:
                st.info("Click any sample digit button (0–9) to run inference.")
        else:
            try:
                _run_inference(image_to_predict, polarity_mode)
            except ValueError as exc:
                st.warning(str(exc))


def _render_benchmarks_tab() -> None:
    """Render saved MNIST evaluation metrics and confusion matrix."""
    st.subheader("MNIST Test Set Evaluation (10,000 Images)")

    if DEFAULT_METRICS_REPORT_PATH.is_file():
        metrics = json.loads(DEFAULT_METRICS_REPORT_PATH.read_text(encoding="utf-8"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test Accuracy", f"{metrics.get('test_accuracy', 0) * 100:.2f}%")
        c2.metric("Test Loss", f"{metrics.get('test_loss', 0):.4f}")
        c3.metric("Macro F1", f"{metrics.get('macro_avg_f1', 0):.4f}")
        c4.metric("Weighted F1", f"{metrics.get('weighted_avg_f1', 0):.4f}")
    else:
        st.info("Evaluation metrics JSON not found. Run `python evaluate_model.py` to generate it.")

    if DEFAULT_CONFUSION_MATRIX_PATH.is_file():
        st.image(
            str(DEFAULT_CONFUSION_MATRIX_PATH),
            caption="MNIST Confusion Matrix",
            use_container_width=True,
        )

    if DEFAULT_CLASSIFICATION_REPORT_PATH.is_file():
        with st.expander("Classification Report"):
            st.code(
                DEFAULT_CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8"),
                language="text",
            )


def main() -> None:
    """Render the Streamlit application."""
    st.title("🔢 Numeral — Handwritten Digit Recognition")
    st.caption(
        "Convolutional Neural Network (TensorFlow/Keras) trained on MNIST · "
        "OpenCV center-of-mass preprocessing"
    )

    if not Path(DEFAULT_MODEL_PATH).is_file():
        st.error(
            f"Trained model not found at `{DEFAULT_MODEL_PATH}`. "
            "Run `python train_model.py` first."
        )
        return

    tab_predict, tab_benchmarks = st.tabs(["Predict Digit", "Model Benchmarks"])
    with tab_predict:
        _render_predict_tab()
    with tab_benchmarks:
        _render_benchmarks_tab()


if __name__ == "__main__":
    main()
