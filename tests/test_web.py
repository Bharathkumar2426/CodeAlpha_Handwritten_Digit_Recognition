"""ASGI integration tests for the Starlette web application."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import unittest

import cv2
import numpy as np
from PIL import Image

from src.config import DEFAULT_METRICS_REPORT_PATH, DEFAULT_MODEL_PATH
from src.web import app


async def _asgi_request(
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    """Execute a single ASGI HTTP request against the Starlette app."""
    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    sent_body = False
    disconnect_event = asyncio.Event()
    status_code = 500
    response_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect_event.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        nonlocal status_code, response_headers
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            response_headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                disconnect_event.set()

    await app(scope, receive, send)
    return status_code, response_headers, b"".join(chunks)


def _encode_png_bytes(draw_digit: bool = True) -> bytes:
    """Create a PNG image in memory, optionally drawing a digit 7."""
    canvas = np.full((200, 200, 3), 255, dtype=np.uint8)
    if draw_digit:
        cv2.line(canvas, (60, 40), (140, 40), (0, 0, 0), 10)
        cv2.line(canvas, (140, 40), (70, 160), (0, 0, 0), 10)
    buf = io.BytesIO()
    Image.fromarray(canvas).save(buf, format="PNG")
    return buf.getvalue()


class TestWebAPI(unittest.TestCase):
    """Tests for index, health, metrics, and predict endpoints."""

    def test_index_serves_html(self) -> None:
        status, headers, body = asyncio.run(_asgi_request("GET", "/"))
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("content-type", ""))
        self.assertIn(b"Numeral", body)

    def test_health_endpoint(self) -> None:
        status, _, body = asyncio.run(_asgi_request("GET", "/api/health"))
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(payload["model_available"], DEFAULT_MODEL_PATH.is_file())

    @unittest.skipUnless(
        DEFAULT_METRICS_REPORT_PATH.is_file(),
        "Evaluation metrics JSON not present.",
    )
    def test_metrics_endpoint(self) -> None:
        status, _, body = asyncio.run(_asgi_request("GET", "/api/metrics"))
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertIn("test_accuracy_pct", payload)
        self.assertIn("classification_report", payload)

    def test_predict_missing_payload_returns_400(self) -> None:
        payload = json.dumps({}).encode("utf-8")
        status, _, body = asyncio.run(
            _asgi_request(
                "POST",
                "/api/predict",
                headers={"content-type": "application/json"},
                body=payload,
            )
        )
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(body.decode("utf-8")))

    @unittest.skipUnless(
        DEFAULT_MODEL_PATH.is_file(),
        "Trained model artifact not present on disk.",
    )
    def test_predict_blank_image_returns_400(self) -> None:
        b64 = base64.b64encode(_encode_png_bytes(draw_digit=False)).decode("ascii")
        payload = json.dumps({"image_data": f"data:image/png;base64,{b64}"}).encode(
            "utf-8"
        )
        status, _, body = asyncio.run(
            _asgi_request(
                "POST",
                "/api/predict",
                headers={"content-type": "application/json"},
                body=payload,
            )
        )
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(body.decode("utf-8")))

    @unittest.skipUnless(
        DEFAULT_MODEL_PATH.is_file(),
        "Trained model artifact not present on disk.",
    )
    def test_predict_valid_json_digit_succeeds(self) -> None:
        b64 = base64.b64encode(_encode_png_bytes(draw_digit=True)).decode("ascii")
        payload = json.dumps(
            {"image_data": f"data:image/png;base64,{b64}", "mode": "light_bg"}
        ).encode("utf-8")
        status, _, body = asyncio.run(
            _asgi_request(
                "POST",
                "/api/predict",
                headers={"content-type": "application/json"},
                body=payload,
            )
        )
        self.assertEqual(status, 200)
        result = json.loads(body.decode("utf-8"))
        self.assertIn(result["predicted_digit"], range(10))
        self.assertEqual(len(result["probabilities"]), 10)
        self.assertTrue(result["preview_data_url"].startswith("data:image/png;base64,"))


if __name__ == "__main__":
    unittest.main()
