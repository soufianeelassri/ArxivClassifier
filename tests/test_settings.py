"""Tests for src.settings — config loading and project root resolution."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from omegaconf import DictConfig

from src.settings import get_project_root, load_config


class TestLoadConfig:
    """Tests for configuration loading."""

    def test_loads_default_config(self) -> None:
        config = load_config()
        assert isinstance(config, DictConfig)
        assert hasattr(config, "data")
        assert hasattr(config, "model")
        assert hasattr(config, "training")

    def test_default_model_backbone(self) -> None:
        config = load_config()
        assert config.model.backbone == "allenai/scibert_scivocab_uncased"

    def test_default_num_labels(self) -> None:
        config = load_config()
        assert config.model.num_labels == 8

    def test_default_sample_size(self) -> None:
        config = load_config()
        assert config.data.sample_size == 15000

    def test_overrides_applied(self) -> None:
        config = load_config(overrides=["training.epochs=5", "training.batch_size=8"])
        assert config.training.epochs == 5
        assert config.training.batch_size == 8

    def test_nested_overrides(self) -> None:
        config = load_config(overrides=["model.dropout=0.3"])
        assert config.model.dropout == 0.3

    def test_env_var_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ARXIV_training__epochs", "3")
        config = load_config()
        # Environment overrides use double underscore for nesting
        assert config.training.epochs == 3

    def test_config_has_all_sections(self) -> None:
        config = load_config()
        sections = {"data", "model", "training", "evaluation", "visualization", "logging"}
        for section in sections:
            assert hasattr(config, section), f"Missing config section: {section}"


class TestGetProjectRoot:
    """Tests for project root resolution."""

    def test_returns_path(self) -> None:
        root = get_project_root()
        assert isinstance(root, Path)

    def test_root_contains_src(self) -> None:
        root = get_project_root()
        assert (root / "src").exists()

    def test_root_contains_configs(self) -> None:
        root = get_project_root()
        assert (root / "configs").exists()
