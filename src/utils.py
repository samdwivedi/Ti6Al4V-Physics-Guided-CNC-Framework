"""Portable path, configuration, seeding, and I/O utilities."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml


def get_project_root() -> Path:
    """Resolve the repository root dynamically without hardcoded machine paths."""
    return Path(__file__).resolve().parent.parent


def load_yaml(relative_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file relative to the project root."""
    path = Path(relative_path)
    if not path.is_absolute():
        path = get_project_root() / path
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_configs() -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Load both config/config.yaml and config/model_config.yaml."""
    return load_yaml("config/config.yaml"), load_yaml("config/model_config.yaml")


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (get_project_root() / p)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if missing and return its Path."""
    p = resolve_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic random seeds for Python and NumPy."""
    random.seed(seed)
    np.random.seed(seed)


def compute_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest for data-provenance verification."""
    p = resolve_path(file_path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(data: Any, path: str | Path) -> Path:
    """Write a JSON artifact with UTF-8 encoding and clean indentation."""
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    return p


def load_json(path: str | Path) -> Any:
    """Read a JSON file."""
    p = resolve_path(path)
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)
