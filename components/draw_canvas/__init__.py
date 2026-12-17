"""Custom zero-dependency HTML5 whiteboard drawing component for Streamlit."""

from __future__ import annotations

from pathlib import Path
import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).resolve().parent
_draw_canvas = components.declare_component("draw_canvas", path=str(_COMPONENT_DIR))


def draw_canvas(
    *,
    stroke_width: int = 16,
    canvas_size: int = 280,
    key: str = "digit_canvas",
) -> str | None:
    """Render an interactive whiteboard canvas and return a PNG data URL on stroke end."""
    return _draw_canvas(
        stroke_width=stroke_width,
        canvas_size=canvas_size,
        key=key,
        default=None,
    )
