"""Load and validate a CampusFlow study configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    """Return a configuration dictionary and its project-root directory."""
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    required = ("project", "video", "processing", "scene")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing required configuration section(s): {', '.join(missing)}")

    # Configuration files live at <project>/config/<scene>.yaml.
    project_root = config_path.parent.parent
    video_path = project_root / config["video"]["path"]
    if not video_path.is_file():
        raise FileNotFoundError(f"Configured video was not found: {video_path}")

    return config, project_root
