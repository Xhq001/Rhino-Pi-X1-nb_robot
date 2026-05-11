"""Compatibility wrapper that preserves the legacy `Package/NB/infer_qnn.py` entrypoint."""

from __future__ import annotations

try:
    from .scripts.infer_qnn import *  # noqa: F403
    from .scripts.infer_qnn import main
except ImportError:
    from scripts.infer_qnn import *  # noqa: F403
    from scripts.infer_qnn import main


if __name__ == "__main__":
    main()
