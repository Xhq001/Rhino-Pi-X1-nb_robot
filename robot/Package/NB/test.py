"""Compatibility wrapper that preserves the legacy `Package/NB/test.py` entrypoint."""

from __future__ import annotations

try:
    from .scripts.test import *  # noqa: F403
    from .scripts.test import main
except ImportError:
    from scripts.test import *  # noqa: F403
    from scripts.test import main


if __name__ == "__main__":
    main()
