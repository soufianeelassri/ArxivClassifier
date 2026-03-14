"""Tests for src.data.label_utils — LabelEncoder encoding, decoding, persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.data.label_utils import LabelEncoder
from src.data.preprocessing import DOMAIN_LABELS


class TestLabelEncoderFit:
    """Tests for LabelEncoder fitting."""

    def test_fit_with_defaults(self) -> None:
        enc = LabelEncoder()
        enc.fit()
        assert enc.num_labels == 8
        assert enc.label_names == DOMAIN_LABELS

    def test_fit_with_custom_labels(self) -> None:
        custom = ["Alpha", "Beta", "Gamma"]
        enc = LabelEncoder()
        enc.fit(custom)
        assert enc.num_labels == 3
        assert enc.label_names == sorted(custom)

    def test_fit_returns_self(self) -> None:
        enc = LabelEncoder()
        result = enc.fit()
        assert result is enc

    def test_unfitted_transform_raises(self) -> None:
        enc = LabelEncoder()
        with pytest.raises(RuntimeError, match="not fitted"):
            enc.transform([["Physics"]])

    def test_unfitted_inverse_transform_raises(self) -> None:
        enc = LabelEncoder()
        with pytest.raises(RuntimeError, match="not fitted"):
            enc.inverse_transform(np.zeros((1, 8)))


class TestLabelEncoderTransform:
    """Tests for label encoding and decoding."""

    @pytest.fixture
    def encoder(self) -> LabelEncoder:
        enc = LabelEncoder()
        enc.fit()
        return enc

    def test_single_label(self, encoder: LabelEncoder) -> None:
        result = encoder.transform([["Physics"]])
        assert result.shape == (1, 8)
        assert result.sum() == 1
        physics_idx = DOMAIN_LABELS.index("Physics")
        assert result[0, physics_idx] == 1

    def test_multi_label(self, encoder: LabelEncoder) -> None:
        result = encoder.transform([["Physics", "Mathematics"]])
        assert result.shape == (1, 8)
        assert result.sum() == 2

    def test_batch_encoding(self, encoder: LabelEncoder) -> None:
        domain_lists = [["Physics"], ["Computer Science", "Statistics"]]
        result = encoder.transform(domain_lists)
        assert result.shape == (2, 8)
        assert result[0].sum() == 1
        assert result[1].sum() == 2

    def test_inverse_transform_roundtrip(self, encoder: LabelEncoder) -> None:
        original = [["Mathematics", "Physics"]]
        encoded = encoder.transform(original)
        decoded = encoder.inverse_transform(encoded)
        assert sorted(decoded[0]) == sorted(original[0])

    def test_inverse_empty_row(self, encoder: LabelEncoder) -> None:
        zeros = np.zeros((1, 8), dtype=int)
        decoded = encoder.inverse_transform(zeros)
        assert decoded == [[]]

    def test_all_labels_encoded(self, encoder: LabelEncoder) -> None:
        result = encoder.transform([DOMAIN_LABELS])
        assert result.shape == (1, 8)
        assert result.sum() == 8
        assert np.all(result == 1)

    def test_output_is_binary(self, encoder: LabelEncoder) -> None:
        result = encoder.transform([["Physics", "Biology"]])
        unique_vals = set(result.flatten())
        assert unique_vals.issubset({0, 1})


class TestLabelEncoderPersistence:
    """Tests for save/load functionality."""

    def test_save_creates_file(self, tmp_dir: Path) -> None:
        enc = LabelEncoder()
        enc.fit()
        path = tmp_dir / "label_mapping.json"
        enc.save(path)
        assert path.exists()

    def test_save_valid_json(self, tmp_dir: Path) -> None:
        enc = LabelEncoder()
        enc.fit()
        path = tmp_dir / "label_mapping.json"
        enc.save(path)
        with open(path) as f:
            data = json.load(f)
        assert "label_to_idx" in data
        assert "idx_to_label" in data
        assert "num_labels" in data
        assert "label_names" in data

    def test_load_roundtrip(self, tmp_dir: Path) -> None:
        enc = LabelEncoder()
        enc.fit()
        path = tmp_dir / "label_mapping.json"
        enc.save(path)

        loaded = LabelEncoder.load(path)
        assert loaded.num_labels == enc.num_labels
        assert loaded.label_names == enc.label_names

    def test_loaded_encoder_transforms_correctly(self, tmp_dir: Path) -> None:
        enc = LabelEncoder()
        enc.fit()
        path = tmp_dir / "label_mapping.json"
        enc.save(path)

        loaded = LabelEncoder.load(path)
        original_result = enc.transform([["Physics", "Mathematics"]])
        loaded_result = loaded.transform([["Physics", "Mathematics"]])
        np.testing.assert_array_equal(original_result, loaded_result)

    def test_save_creates_parent_dirs(self, tmp_dir: Path) -> None:
        enc = LabelEncoder()
        enc.fit()
        path = tmp_dir / "nested" / "dir" / "mapping.json"
        enc.save(path)
        assert path.exists()


class TestLabelEncoderMapping:
    """Tests for get_mapping()."""

    def test_mapping_structure(self) -> None:
        enc = LabelEncoder()
        enc.fit()
        mapping = enc.get_mapping()
        assert isinstance(mapping["label_to_idx"], dict)
        assert isinstance(mapping["idx_to_label"], dict)
        assert mapping["num_labels"] == 8
        assert len(mapping["label_names"]) == 8

    def test_mapping_consistency(self) -> None:
        enc = LabelEncoder()
        enc.fit()
        mapping = enc.get_mapping()
        for label, idx in mapping["label_to_idx"].items():
            assert mapping["idx_to_label"][str(idx)] == label
