"""Tests for src.models.classifier — SciBERTClassifier model.

These tests use the real SciBERT model and may be slower.
Mark them with @pytest.mark.slow for optional skipping.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from src.models.classifier import SciBERTClassifier


# ─── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def model_config():
    """Config for a SciBERT classifier (shared across module for speed)."""
    return OmegaConf.create({
        "model": {
            "backbone": "allenai/scibert_scivocab_uncased",
            "head_type": "pooled",
            "num_labels": 8,
            "dropout": 0.1,
            "hidden_dim": 768,
            "bilstm_hidden": 64,
            "bilstm_layers": 1,
        },
        "data": {
            "max_seq_length": 64,
        },
    })


@pytest.fixture(scope="module")
def model(model_config):
    """Create a SciBERTClassifier instance (shared across module)."""
    m = SciBERTClassifier(model_config)
    m.eval()
    return m


@pytest.fixture
def small_input() -> dict[str, torch.Tensor]:
    """Small input batch for testing (batch_size=2, seq_len=32)."""
    torch.manual_seed(42)
    batch_size, seq_len = 2, 32
    return {
        "input_ids": torch.randint(0, 1000, (batch_size, seq_len)),
        "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
    }


# ─── Forward pass ─────────────────────────────────────────────────────────────


class TestSciBERTClassifierForward:
    """Tests for the forward pass."""

    @pytest.mark.slow
    def test_forward_without_labels(self, model: SciBERTClassifier, small_input: dict) -> None:
        result = model(**small_input)
        assert "logits" in result
        assert "loss" not in result
        assert result["logits"].shape == (2, 8)

    @pytest.mark.slow
    def test_forward_with_labels(self, model: SciBERTClassifier, small_input: dict) -> None:
        labels = torch.zeros(2, 8)
        labels[0, 1] = 1  # Computer Science
        labels[1, 5] = 1  # Physics
        result = model(**small_input, labels=labels)
        assert "logits" in result
        assert "loss" in result
        assert result["loss"].ndim == 0  # scalar

    @pytest.mark.slow
    def test_loss_is_positive(self, model: SciBERTClassifier, small_input: dict) -> None:
        labels = torch.zeros(2, 8)
        labels[0, 1] = 1
        result = model(**small_input, labels=labels)
        assert result["loss"].item() > 0

    @pytest.mark.slow
    def test_logits_are_raw(self, model: SciBERTClassifier, small_input: dict) -> None:
        """Logits should be pre-sigmoid (can be negative)."""
        result = model(**small_input)
        # With random weights, logits are unlikely to all be positive
        # Just check they're unbounded floats
        assert result["logits"].dtype == torch.float32


# ─── Predict methods ──────────────────────────────────────────────────────────


class TestSciBERTClassifierPredict:
    """Tests for predict_proba, predict_labels, get_embeddings."""

    @pytest.mark.slow
    def test_predict_proba_range(self, model: SciBERTClassifier, small_input: dict) -> None:
        probs = model.predict_proba(**small_input)
        assert probs.shape == (2, 8)
        assert (probs >= 0).all()
        assert (probs <= 1).all()

    @pytest.mark.slow
    def test_predict_labels_binary(self, model: SciBERTClassifier, small_input: dict) -> None:
        preds = model.predict_labels(**small_input)
        assert preds.shape == (2, 8)
        unique = set(preds.flatten().tolist())
        assert unique.issubset({0, 1})

    @pytest.mark.slow
    def test_predict_labels_custom_thresholds(
        self, model: SciBERTClassifier, small_input: dict
    ) -> None:
        # Very low threshold → more predictions
        low_thresh = torch.full((8,), 0.01)
        preds_low = model.predict_labels(**small_input, thresholds=low_thresh)

        # Very high threshold → fewer predictions
        high_thresh = torch.full((8,), 0.99)
        preds_high = model.predict_labels(**small_input, thresholds=high_thresh)

        assert preds_low.sum() >= preds_high.sum()

    @pytest.mark.slow
    def test_get_embeddings_shape(self, model: SciBERTClassifier, small_input: dict) -> None:
        embeddings = model.get_embeddings(**small_input)
        assert embeddings.shape == (2, 768)

    @pytest.mark.slow
    def test_get_embeddings_no_grad(self, model: SciBERTClassifier, small_input: dict) -> None:
        embeddings = model.get_embeddings(**small_input)
        assert not embeddings.requires_grad


# ─── Freeze / Unfreeze ────────────────────────────────────────────────────────


class TestSciBERTClassifierFreeze:
    """Tests for backbone freezing and unfreezing."""

    @pytest.mark.slow
    def test_freeze_backbone(self, model: SciBERTClassifier) -> None:
        model.freeze_backbone()
        for param in model.backbone.parameters():
            assert not param.requires_grad
        # Head should still be trainable
        for param in model.head.parameters():
            assert param.requires_grad

    @pytest.mark.slow
    def test_unfreeze_backbone(self, model: SciBERTClassifier) -> None:
        model.freeze_backbone()
        model.unfreeze_backbone()
        for param in model.backbone.parameters():
            assert param.requires_grad


# ─── Properties ───────────────────────────────────────────────────────────────


class TestSciBERTClassifierProperties:
    """Tests for model properties."""

    @pytest.mark.slow
    def test_num_parameters_positive(self, model: SciBERTClassifier) -> None:
        assert model.num_parameters > 0

    @pytest.mark.slow
    def test_num_trainable_equals_total(self, model: SciBERTClassifier) -> None:
        """When all params unfrozen, trainable should equal total."""
        model.unfreeze_backbone()
        assert model.num_trainable_parameters == model.num_parameters

    @pytest.mark.slow
    def test_num_trainable_less_when_frozen(self, model: SciBERTClassifier) -> None:
        model.freeze_backbone()
        assert model.num_trainable_parameters < model.num_parameters
        model.unfreeze_backbone()  # Restore


# ─── Save / Load ──────────────────────────────────────────────────────────────


class TestSciBERTClassifierPersistence:
    """Tests for model save/load."""

    @pytest.mark.slow
    def test_save_creates_files(self, model: SciBERTClassifier, tmp_dir: Path) -> None:
        save_path = tmp_dir / "test_model"
        model.save(str(save_path))
        assert (save_path / "model.pt").exists()
        assert (save_path / "config.yaml").exists()

    @pytest.mark.slow
    def test_save_with_label_mapping(self, model: SciBERTClassifier, tmp_dir: Path) -> None:
        save_path = tmp_dir / "test_model"
        mapping = {"label_to_idx": {"Physics": 0}, "idx_to_label": {"0": "Physics"}}
        model.save(str(save_path), label_mapping=mapping)
        assert (save_path / "label_mapping.json").exists()

    @pytest.mark.slow
    def test_load_roundtrip(self, model: SciBERTClassifier, tmp_dir: Path, small_input: dict) -> None:
        save_path = tmp_dir / "test_model"
        model.eval()
        model.save(str(save_path))

        loaded = SciBERTClassifier.load(str(save_path), device="cpu")
        loaded.eval()

        # Both models should produce same output
        with torch.no_grad():
            orig_out = model(**small_input)["logits"]
            load_out = loaded(**small_input)["logits"]
        torch.testing.assert_close(orig_out, load_out)

    @pytest.mark.slow
    def test_loaded_model_in_eval_mode(self, model: SciBERTClassifier, tmp_dir: Path) -> None:
        save_path = tmp_dir / "test_model"
        model.save(str(save_path))
        loaded = SciBERTClassifier.load(str(save_path))
        assert not loaded.training


# ─── Different head types ─────────────────────────────────────────────────────


class TestSciBERTClassifierHeadTypes:
    """Test model creation with different head types."""

    @pytest.mark.slow
    @pytest.mark.parametrize("head_type", ["pooled", "meanpool", "attention", "bilstm"])
    def test_head_type_forward(self, head_type: str) -> None:
        config = OmegaConf.create({
            "model": {
                "backbone": "allenai/scibert_scivocab_uncased",
                "head_type": head_type,
                "num_labels": 8,
                "dropout": 0.1,
                "hidden_dim": 768,
                "bilstm_hidden": 64,
                "bilstm_layers": 1,
            },
            "data": {"max_seq_length": 32},
        })
        m = SciBERTClassifier(config)
        m.eval()

        input_ids = torch.randint(0, 1000, (2, 32))
        mask = torch.ones(2, 32, dtype=torch.long)
        result = m(input_ids, mask)
        assert result["logits"].shape == (2, 8)
