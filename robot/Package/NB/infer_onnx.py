"""Compatibility wrapper that preserves the legacy `Package/NB/infer_onnx.py` entrypoint."""

from __future__ import annotations

try:
    from .scripts.infer_onnx import *  # noqa: F403
    from .scripts.infer_onnx import main
except ImportError:
    from scripts.infer_onnx import *  # noqa: F403
    from scripts.infer_onnx import main


if __name__ == "__main__":
    main()
