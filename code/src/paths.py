"""Shared path utilities for work2 ROI-guided mammography experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

WORK2_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = WORK2_ROOT.parent


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_from_work2(relative: str | Path) -> Path:
    return (WORK2_ROOT / relative).resolve()


def to_project_relative(path: Path) -> str:
    """Store paths relative to Paper-Project root using forward slashes."""
    resolved = path.resolve()
    return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
