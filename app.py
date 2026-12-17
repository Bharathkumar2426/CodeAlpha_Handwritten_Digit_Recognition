"""Web server entry point for the Handwritten Digit Recognition application."""

from __future__ import annotations

import argparse
from typing import Sequence

import uvicorn

from src.web import app

__all__ = ["app", "main"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the web server."""
    parser = argparse.ArgumentParser(
        description="Run the Handwritten Digit Recognition web application."
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)."
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="Bind port (default: 8000)."
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Start the Uvicorn ASGI server."""
    args = parse_args(argv)
    uvicorn.run(
        "src.web:app" if args.reload else app,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
