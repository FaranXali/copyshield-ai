"""Configuration loader and path resolution for CopyShield AI."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# Resolve repository root dynamically so no paths are hard-coded.
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = BASE_DIR / "config.yaml"


def is_serverless() -> bool:
    """Return True when running in a read-only serverless environment (e.g. Vercel)."""
    return bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))


def resolve_path(relative_or_absolute: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(relative_or_absolute)
    if path.is_absolute():
        return path
    return (BASE_DIR / path).resolve()


@lru_cache(maxsize=4)
def load_config(config_path: str | None = None) -> dict[str, Any]:
    """Load and validate YAML configuration with caching."""
    target = Path(config_path).resolve() if config_path else DEFAULT_CONFIG_PATH
    if not target.exists():
        raise FileNotFoundError(f"Configuration file not found: {target}")

    with target.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ValueError("Configuration YAML must define a top-level mapping.")

    _validate_config(data)
    return data


def _validate_config(cfg: dict[str, Any]) -> None:
    """Ensure critical scoring weights and thresholds are coherent."""
    risk = cfg.get("risk_scoring", {})
    sem_w = float(risk.get("semantic_weight", 0.6))
    ext_w = float(risk.get("exact_weight", 0.4))
    if sem_w < 0 or ext_w < 0 or abs((sem_w + ext_w) - 1.0) > 1e-6:
        raise ValueError(
            f"risk_scoring weights must be non-negative and sum to 1.0 (got {sem_w} + {ext_w})."
        )

    thresholds = risk.get("thresholds", {})
    low_max = int(thresholds.get("low_max", 30))
    medium_max = int(thresholds.get("medium_max", 65))
    high_max = int(thresholds.get("high_max", 100))
    if not (0 <= low_max < medium_max <= high_max <= 100):
        raise ValueError(
            f"Invalid risk_scoring thresholds: low_max={low_max}, medium_max={medium_max}, high_max={high_max}."
        )


def ensure_directories(cfg: dict[str, Any] | None = None) -> dict[str, Path]:
    """Ensure all configured data directories exist and return resolved paths.

    Gracefully skips directory creation on read-only serverless filesystems.
    """
    config = cfg or load_config()
    paths_cfg = config.get("paths", {})
    resolved: dict[str, Path] = {}
    for key, raw_path in paths_cfg.items():
        path = resolve_path(raw_path)
        if not is_serverless():
            try:
                if key.endswith("_dir"):
                    path.mkdir(parents=True, exist_ok=True)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
        resolved[key] = path
    return resolved


def clear_config_cache() -> None:
    """Clear cached config (useful in tests)."""
    load_config.cache_clear()
