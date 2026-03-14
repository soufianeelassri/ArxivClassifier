"""Tests for src.utils — I/O helpers, reproducibility, logging."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.utils.io import load_csv, load_json, load_yaml, save_csv, save_json, save_yaml
from src.utils.reproducibility import seed_everything


# ─── I/O: JSON ────────────────────────────────────────────────────────────────


class TestJsonIO:
    """Tests for JSON save/load."""

    def test_save_and_load_dict(self, tmp_dir: Path) -> None:
        data = {"key": "value", "num": 42, "list": [1, 2, 3]}
        path = tmp_dir / "test.json"
        save_json(data, path)
        loaded = load_json(path)
        assert loaded == data

    def test_save_creates_parent_dirs(self, tmp_dir: Path) -> None:
        path = tmp_dir / "nested" / "dir" / "test.json"
        save_json({"a": 1}, path)
        assert path.exists()

    def test_save_unicode(self, tmp_dir: Path) -> None:
        data = {"text": "caf\u00e9 \u00fc\u00f1\u00ee\u00e7\u00f8d\u00e9"}
        path = tmp_dir / "unicode.json"
        save_json(data, path)
        loaded = load_json(path)
        assert loaded == data

    def test_load_nonexistent_raises(self, tmp_dir: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_json(tmp_dir / "nonexistent.json")


# ─── I/O: CSV ─────────────────────────────────────────────────────────────────


class TestCsvIO:
    """Tests for CSV save/load."""

    def test_save_and_load_dataframe(self, tmp_dir: Path) -> None:
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        path = tmp_dir / "test.csv"
        save_csv(df, path)
        loaded = load_csv(path)
        pd.testing.assert_frame_equal(df, loaded)

    def test_save_creates_parent_dirs(self, tmp_dir: Path) -> None:
        df = pd.DataFrame({"col": [1]})
        path = tmp_dir / "nested" / "test.csv"
        save_csv(df, path)
        assert path.exists()

    def test_no_index_column(self, tmp_dir: Path) -> None:
        df = pd.DataFrame({"a": [1, 2]})
        path = tmp_dir / "test.csv"
        save_csv(df, path)
        loaded = load_csv(path)
        assert "Unnamed: 0" not in loaded.columns


# ─── I/O: YAML ────────────────────────────────────────────────────────────────


class TestYamlIO:
    """Tests for YAML save/load."""

    def test_save_and_load(self, tmp_dir: Path) -> None:
        data = {"training": {"epochs": 10, "lr": 0.001}, "model": {"type": "bert"}}
        path = tmp_dir / "config.yaml"
        save_yaml(data, path)
        loaded = load_yaml(path)
        assert loaded == data

    def test_save_creates_parent_dirs(self, tmp_dir: Path) -> None:
        path = tmp_dir / "nested" / "config.yaml"
        save_yaml({"key": "val"}, path)
        assert path.exists()


# ─── Reproducibility ─────────────────────────────────────────────────────────


class TestSeedEverything:
    """Tests for seed_everything."""

    def test_python_random_deterministic(self) -> None:
        seed_everything(42)
        val1 = random.random()
        seed_everything(42)
        val2 = random.random()
        assert val1 == val2

    def test_numpy_deterministic(self) -> None:
        seed_everything(42)
        val1 = np.random.rand(5)
        seed_everything(42)
        val2 = np.random.rand(5)
        np.testing.assert_array_equal(val1, val2)

    def test_torch_deterministic(self) -> None:
        seed_everything(42)
        val1 = torch.rand(5)
        seed_everything(42)
        val2 = torch.rand(5)
        torch.testing.assert_close(val1, val2)

    def test_different_seeds_different_results(self) -> None:
        seed_everything(42)
        val1 = np.random.rand(5)
        seed_everything(99)
        val2 = np.random.rand(5)
        assert not np.array_equal(val1, val2)

    def test_sets_environment_variable(self) -> None:
        seed_everything(123)
        assert os.environ["PYTHONHASHSEED"] == "123"

    def test_cudnn_settings(self) -> None:
        seed_everything(42)
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False
