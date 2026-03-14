"""Configuration management using OmegaConf.

Loads YAML configs, merges CLI overrides, and provides typed access
to all project settings.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


_PROJECT_ROOT = Path(__file__).parent.parent


def load_config(
    config_path: str = "configs/default.yaml",
    overrides: list[str] | None = None,
) -> DictConfig:
    """Load configuration from YAML file with optional CLI overrides.

    Args:
        config_path: Path to YAML config file (relative to project root or absolute).
        overrides: List of dot-notation overrides, e.g. ["training.epochs=5"].

    Returns:
        Merged DictConfig with all settings.
    """
    config_path_resolved = Path(config_path)
    if not config_path_resolved.is_absolute():
        config_path_resolved = _PROJECT_ROOT / config_path_resolved

    base_cfg = OmegaConf.load(str(config_path_resolved))

    if overrides:
        override_cfg = OmegaConf.from_dotlist(overrides)
        base_cfg = OmegaConf.merge(base_cfg, override_cfg)

    # Merge environment variable overrides (ARXIV_ prefix)
    env_overrides = _collect_env_overrides()
    if env_overrides:
        env_cfg = OmegaConf.from_dotlist(env_overrides)
        base_cfg = OmegaConf.merge(base_cfg, env_cfg)

    return base_cfg


def _collect_env_overrides() -> list[str]:
    """Collect environment variables prefixed with ARXIV_ and map to config keys.

    Returns a list of dotlist-style overrides, e.g. ["training.epochs=3"].
    """
    overrides: list[str] = []
    prefix = "ARXIV_"
    for key, value in os.environ.items():
        if key.startswith(prefix):
            config_key = key[len(prefix):].lower().replace("__", ".")
            overrides.append(f"{config_key}={value}")
    return overrides


def get_project_root() -> Path:
    """Return the project root directory."""
    return _PROJECT_ROOT
