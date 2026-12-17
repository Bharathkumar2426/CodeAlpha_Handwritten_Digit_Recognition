"""Starlette web server and REST API for Handwritten Digit Recognition."""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.config import (
    DEFAULT_METRICS_REPORT_PATH,
    DEFAULT_MODEL_PATH,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    configure_logging,
)
from src.model import load_trained_model, predict_digit
from src.preprocessing import PolarityMode, preprocess_image_with_preview

WEB_DIR: Path = PROJECT_ROOT / "web"

logger = configure_logging()
_cached_model: Any | None = None


def get_model():
    """Lazy-load and cache the trained Keras model."""
    global _cached_model
    if _cached_model is None:
        _cached_model = load_trained_model(DEFAULT_MODEL_PATH)
    return _cached_model


def _encode_preview_png(preview_28x28: np.ndarray) -> str:
    """Encode a 28x28 uint8 numpy image as a base64 PNG data URL."""
    buffer = io.BytesIO()
    Image.fromarray(preview_28x28, mode="L").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _decode_data_url(data_url: str) -> bytes:
    """Decode a base64 data URL (or raw base64 string) into bytes."""
    if "," in data_url and data_url.startswith("data:"):
        _, b64_part = data_url.split(",", 1)
    else:
        b64_part = data_url
    try:
        return base64.b64decode(b64_part, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image payload.") from exc


def _parse_polarity_mode(raw_mode: str | None) -> PolarityMode:
    """Validate and normalize polarity mode string."""
    mode = (raw_mode or "auto").strip()
    if mode not in ("auto", "light_bg", "dark_bg"):
        raise ValueError(
            f"Invalid polarity mode '{mode}'. Expected 'auto', 'light_bg', or 'dark_bg'."
        )
    return mode  # type: ignore[return-value]


async def index(request: Request) -> Response:
    """Serve the single-page web application."""
    index_path = WEB_DIR / "index.html"
    if not index_path.is_file():
        return JSONResponse(
            {"error": "Frontend assets not found."}, status_code=404
        )
    return FileResponse(index_path)


async def health(request: Request) -> JSONResponse:
    """Return service and model readiness status."""
    model_exists = DEFAULT_MODEL_PATH.is_file()
    return JSONResponse(
        {
            "status": "ok" if model_exists else "degraded",
            "model_available": model_exists,
        }
    )


async def metrics(request: Request) -> JSONResponse:
    """Return saved MNIST evaluation metrics."""
    if not DEFAULT_METRICS_REPORT_PATH.is_file():
        return JSONResponse(
            {"error": "Evaluation metrics not found. Run evaluate_model.py first."},
            status_code=404,
        )
    payload = json.loads(DEFAULT_METRICS_REPORT_PATH.read_text(encoding="utf-8"))
    payload["confusion_matrix_url"] = (
        "/outputs/confusion_matrix.png"
        if (OUTPUTS_DIR / "confusion_matrix.png").is_file()
        else None
    )
    return JSONResponse(payload)


async def predict(request: Request) -> JSONResponse:
    """Classify an uploaded image or canvas data URL and return probabilities."""
    content_type = request.headers.get("content-type", "")

    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                return JSONResponse(
                    {"error": "Missing 'file' field in multipart request."},
                    status_code=400,
                )
            image_bytes = await upload.read()
            raw_mode = form.get("mode")
            mode = _parse_polarity_mode(str(raw_mode) if raw_mode is not None else None)
        elif "application/json" in content_type:
            body = await request.json()
            if not isinstance(body, dict) or not body.get("image_data"):
                return JSONResponse(
                    {"error": "Missing 'image_data' in JSON body."},
                    status_code=400,
                )
            image_bytes = _decode_data_url(str(body["image_data"]))
            mode = _parse_polarity_mode(body.get("mode"))
        else:
            return JSONResponse(
                {
                    "error": "Unsupported Content-Type. Use multipart/form-data or application/json."
                },
                status_code=415,
            )

        if not image_bytes:
            return JSONResponse({"error": "Empty image payload."}, status_code=400)

        with Image.open(io.BytesIO(image_bytes)) as pil_img:
            image_array = np.array(pil_img.convert("RGBA"))

        start = time.perf_counter()
        tensor, preview_28x28 = preprocess_image_with_preview(image_array, mode=mode)
        model = get_model()
        predicted_digit, confidence, probabilities = predict_digit(model, tensor)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return JSONResponse(
            {
                "predicted_digit": predicted_digit,
                "confidence": round(confidence, 2),
                "probabilities": [round(float(p) * 100.0, 2) for p in probabilities],
                "preview_data_url": _encode_preview_png(preview_28x28),
                "inference_ms": elapsed_ms,
                "mode": mode,
            }
        )
    except FileNotFoundError as exc:
        logger.error("Model missing: %s", exc)
        return JSONResponse({"error": str(exc)}, status_code=503)
    except (ValueError, TypeError, UnidentifiedImageError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        logger.exception("Unexpected inference failure")
        return JSONResponse({"error": f"Prediction failed: {exc}"}, status_code=500)


def create_app() -> Starlette:
    """Create and configure the Starlette ASGI application."""
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    routes = [
        Route("/", endpoint=index, methods=["GET"]),
        Route("/api/health", endpoint=health, methods=["GET"]),
        Route("/api/metrics", endpoint=metrics, methods=["GET"]),
        Route("/api/predict", endpoint=predict, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=str(WEB_DIR)), name="static"),
        Mount(
            "/outputs",
            app=StaticFiles(directory=str(OUTPUTS_DIR)),
            name="outputs",
        ),
    ]
    return Starlette(debug=False, routes=routes)


app = create_app()
