"""Helpers for loading package-local environment variables."""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv


def load_package_env(anchor_file: str) -> Path | None:
    """Load the nearest `.env` found when walking upward from the given file path."""
    anchor_path = Path(anchor_file).resolve()
    for base_dir in [anchor_path.parent, *anchor_path.parents]:
        env_path = base_dir / ".env"
        if env_path.exists():
            load_dotenv(env_path, override=False)
            return env_path
    return None
