"""Shared configuration and repository-relative paths.

Load settings once at the application boundary and pass the resolved values to
components. Loading this module never initializes models or external services.
"""

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / "config" / "settings.yaml"


def project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_yaml(path: str | Path) -> dict[str, Any]:
    with project_path(path).open(encoding="utf-8") as handle:
        settings = yaml.safe_load(handle)
    if not isinstance(settings, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return settings


def load_settings() -> dict[str, Any]:
    """Return a fresh settings mapping; callers may safely resolve overrides."""
    return load_yaml(SETTINGS_PATH)
