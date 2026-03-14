"""Safe file I/O utilities for JSON, CSV, and YAML."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def save_json(data: Any, path: str | Path) -> None:
    """Save data as JSON with safe path handling."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> Any:
    """Load JSON from file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(df: pd.DataFrame, path: str | Path, **kwargs: Any) -> None:
    """Save DataFrame as CSV with safe path handling."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, **kwargs)


def load_csv(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """Load CSV into DataFrame."""
    return pd.read_csv(path, **kwargs)


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    """Save data as YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load YAML from file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
