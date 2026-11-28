"""Configuration loading utilities using relative project paths."""

from pathlib import Path
from typing import Any
import yaml


def get_project_root() -> Path:
    """Return the repository root directory regardless of current working directory."""
    return Path(__file__).resolve().parent.parent.parent


def load_settings(config_path: Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and attach resolved directory Path objects."""
    root = get_project_root()
    path = config_path if config_path is not None else root / "config" / "settings.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as fh:
        settings: dict[str, Any] = yaml.safe_load(fh)

    resolved_paths = {
        key: (root / rel_path).resolve()
        for key, rel_path in settings.get("paths", {}).items()
    }
    settings["project_root"] = root
    settings["resolved_paths"] = resolved_paths
    return settings
