"""Tests for src.inference.predictor — Predictor and BatchPredictor.

These tests require a saved model, so they create one on the fly.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from src.data.preprocessing import DOMAIN_LABELS
from src.models.classifier import SciBERTClassifier


@pytest.fixture(scope="module")
def saved_model_dir(tmp_path_factory) -> Path:
    """Create and save a model for inference tests (shared across module)."""
    model_dir = tmp_path_factory.mktemp("model")

    config = OmegaConf.create({
        "model": {
            "backbone": "allenai/scibert_scivocab_uncased",
            "head_type": "pooled",
            "num_labels": 8,
            "dropout": 0.1,
            "hidden_dim": 768,
            "bilstm_hidden": 64,
            "bilstm_layers": 1,
        },
        "data": {"max_seq_length": 64},
    })
    model = SciBERTClassifier(config)
    model.eval()

    # Save model
    label_mapping = {
        "label_to_idx": {name: i for i, name in enumerate(DOMAIN_LABELS)},
        "idx_to_label": {str(i): name for i, name in enumerate(DOMAIN_LABELS)},
        "num_labels": 8,
        "label_names": DOMAIN_LABELS,
    }
    model.save(str(model_dir), label_mapping=label_mapping)

    return model_dir


@pytest.mark.slow
class TestPredictor:
    """Tests for the Predictor class."""

    def test_init_loads_model(self, saved_model_dir: Path) -> None:
        from src.inference.predictor import Predictor

        predictor = Predictor(str(saved_model_dir), device="cpu")
        assert predictor.model is not None
        assert predictor.device == "cpu"

    def test_predict_single(self, saved_model_dir: Path) -> None:
        from src.inference.predictor import Predictor

        predictor = Predictor(str(saved_model_dir), device="cpu")
        result = predictor.predict(
            "We present a deep learning model for image classification."
        )
        assert "labels" in result
        assert "probabilities" in result
        assert "embeddings" in result
        assert isinstance(result["labels"], list)
        assert isinstance(result["probabilities"], dict)
        assert len(result["probabilities"]) == 8

    def test_predict_probabilities_range(self, saved_model_dir: Path) -> None:
        from src.inference.predictor import Predictor

        predictor = Predictor(str(saved_model_dir), device="cpu")
        result = predictor.predict("Quantum mechanics in condensed matter systems.")
        for prob in result["probabilities"].values():
            assert 0.0 <= prob <= 1.0

    def test_predict_labels_are_valid_domains(self, saved_model_dir: Path) -> None:
        from src.inference.predictor import Predictor

        predictor = Predictor(str(saved_model_dir), device="cpu")
        result = predictor.predict("Statistical analysis of gene expression data.")
        for label in result["labels"]:
            assert label in DOMAIN_LABELS

    def test_predict_embeddings_dimension(self, saved_model_dir: Path) -> None:
        from src.inference.predictor import Predictor

        predictor = Predictor(str(saved_model_dir), device="cpu")
        result = predictor.predict("A paper about mathematics.")
        assert len(result["embeddings"]) == 768

    def test_predict_batch(self, saved_model_dir: Path) -> None:
        from src.inference.predictor import Predictor

        predictor = Predictor(str(saved_model_dir), device="cpu")
        texts = [
            "Deep learning for natural language processing.",
            "Quantum chromodynamics at high energy.",
            "Bayesian optimization for hyperparameter tuning.",
        ]
        results = predictor.predict_batch(texts, batch_size=2)
        assert len(results) == 3
        for r in results:
            assert "labels" in r
            assert "probabilities" in r

    def test_predict_with_custom_thresholds(self, saved_model_dir: Path) -> None:
        from src.inference.predictor import Predictor

        # Save thresholds
        thresholds = np.full(8, 0.9)
        thresh_path = str(saved_model_dir / "custom_thresholds.npy")
        np.save(thresh_path, thresholds)

        predictor = Predictor(
            str(saved_model_dir), device="cpu", thresholds_path=thresh_path
        )
        result = predictor.predict("Some abstract text about science.")
        # With very high thresholds, likely fewer predictions
        assert isinstance(result["labels"], list)


@pytest.mark.slow
class TestBatchPredictor:
    """Tests for the BatchPredictor class."""

    def test_predict_csv(self, saved_model_dir: Path, tmp_dir: Path) -> None:
        from src.inference.batch_predictor import BatchPredictor
        from src.inference.predictor import Predictor

        # Create input CSV
        input_path = tmp_dir / "input.csv"
        df = pd.DataFrame({
            "abstract": [
                "Deep learning for computer vision.",
                "Quantum field theory applications.",
            ]
        })
        df.to_csv(input_path, index=False)

        output_path = tmp_dir / "output.csv"
        predictor = Predictor(str(saved_model_dir), device="cpu")
        batch_pred = BatchPredictor(predictor)
        result_df = batch_pred.predict_csv(
            str(input_path), str(output_path), batch_size=2
        )

        assert output_path.exists()
        assert "predicted_labels" in result_df.columns
        # Should have probability columns for each label
        for label in DOMAIN_LABELS:
            assert f"prob_{label}" in result_df.columns

    def test_missing_column_raises(self, saved_model_dir: Path, tmp_dir: Path) -> None:
        from src.inference.batch_predictor import BatchPredictor
        from src.inference.predictor import Predictor

        input_path = tmp_dir / "bad_input.csv"
        pd.DataFrame({"text": ["hello"]}).to_csv(input_path, index=False)

        predictor = Predictor(str(saved_model_dir), device="cpu")
        batch_pred = BatchPredictor(predictor)

        with pytest.raises(ValueError, match="Column 'abstract' not found"):
            batch_pred.predict_csv(
                str(input_path), str(tmp_dir / "out.csv")
            )
