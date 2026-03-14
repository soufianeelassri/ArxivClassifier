"""Shared test fixtures for the ArXiv Classifier test suite.

Provides reusable fixtures for configs, fake data, models, and more.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Generator

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import DictConfig, OmegaConf


# ---------------------------------------------------------------------------
# Configuration fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def base_config() -> DictConfig:
    """Minimal DictConfig that mirrors configs/default.yaml structure."""
    return OmegaConf.create({
        "data": {
            "raw_path": "data/raw/arxiv-metadata-oai-snapshot.json",
            "processed_dir": "data/processed",
            "sample_size": 100,
            "min_abstract_length": 50,
            "train_ratio": 0.70,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
            "max_seq_length": 64,
            "num_workers": 0,
            "seed": 42,
        },
        "model": {
            "backbone": "allenai/scibert_scivocab_uncased",
            "head_type": "pooled",
            "num_labels": 8,
            "dropout": 0.1,
            "hidden_dim": 768,
            "bilstm_hidden": 64,
            "bilstm_layers": 1,
            "freeze_backbone_epochs": 0,
        },
        "training": {
            "epochs": 2,
            "batch_size": 2,
            "learning_rate": 2.0e-5,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "max_grad_norm": 1.0,
            "grad_accumulation_steps": 1,
            "mixed_precision": False,
            "early_stopping_patience": 3,
            "early_stopping_metric": "val_f1_micro",
            "checkpoint_dir": "outputs/checkpoints",
            "resume_from": None,
            "use_wandb": False,
            "wandb_project": "arxiv-classifier",
            "wandb_run_name": None,
        },
        "evaluation": {
            "threshold_optimization": True,
            "threshold_metric": "f1",
            "error_analysis_top_k": 5,
        },
        "visualization": {
            "output_dir": "outputs/figures",
            "dpi": 72,
            "format": "png",
            "tsne_perplexity": 5,
            "tsne_n_samples": 50,
        },
        "logging": {
            "level": "WARNING",
            "log_file": None,
        },
    })


# ---------------------------------------------------------------------------
# Label / data fixtures
# ---------------------------------------------------------------------------

DOMAIN_LABELS = [
    "Biology",
    "Computer Science",
    "Economics",
    "Electrical Engineering",
    "Mathematics",
    "Physics",
    "Quantitative Finance",
    "Statistics",
]

NUM_LABELS = len(DOMAIN_LABELS)


@pytest.fixture
def label_mapping() -> dict[int, str]:
    """Index-to-label mapping for all 8 domains."""
    return {i: name for i, name in enumerate(DOMAIN_LABELS)}


@pytest.fixture
def sample_abstracts() -> list[str]:
    """Small set of realistic scientific abstracts."""
    return [
        (
            "We present a novel deep learning architecture for image "
            "classification that achieves state-of-the-art results on "
            "ImageNet. Our approach uses residual connections and attention "
            "mechanisms to improve feature extraction."
        ),
        (
            "This paper studies the quantum entanglement properties of "
            "two-qubit systems under decoherence. We derive analytical "
            "solutions for the density matrix evolution and compute "
            "concurrence as a function of time."
        ),
        (
            "We analyze the convergence properties of stochastic gradient "
            "descent for non-convex optimization problems. Our main result "
            "shows that SGD converges to a local minimum at a rate of "
            "O(1/sqrt(T)) under mild assumptions."
        ),
        (
            "A genome-wide association study identifies novel genetic loci "
            "associated with Alzheimer's disease. We analyzed data from "
            "50,000 participants and found significant associations at "
            "five previously unreported loci."
        ),
        (
            "This paper proposes an econometric model for predicting "
            "financial market volatility using high-frequency trading data. "
            "We show that our model outperforms GARCH variants on multiple "
            "asset classes."
        ),
    ]


@pytest.fixture
def sample_binary_labels() -> np.ndarray:
    """Binary label matrix matching sample_abstracts (5 samples, 8 labels)."""
    # CS, Physics, Math+Stats, Biology, Economics+QFin
    return np.array([
        [0, 1, 0, 0, 0, 0, 0, 0],  # Computer Science
        [0, 0, 0, 0, 0, 1, 0, 0],  # Physics
        [0, 1, 0, 0, 1, 0, 0, 1],  # CS + Math + Stats
        [1, 0, 0, 0, 0, 0, 0, 0],  # Biology
        [0, 0, 1, 0, 0, 0, 1, 0],  # Economics + QFin
    ], dtype=np.float32)


@pytest.fixture
def sample_probabilities() -> np.ndarray:
    """Probability predictions matching sample_binary_labels."""
    return np.array([
        [0.05, 0.92, 0.10, 0.08, 0.12, 0.15, 0.03, 0.18],
        [0.02, 0.08, 0.03, 0.05, 0.15, 0.95, 0.01, 0.07],
        [0.04, 0.88, 0.06, 0.12, 0.85, 0.10, 0.02, 0.78],
        [0.91, 0.06, 0.04, 0.03, 0.05, 0.08, 0.02, 0.07],
        [0.03, 0.10, 0.87, 0.05, 0.08, 0.04, 0.82, 0.15],
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# Temporary directory fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_dir() -> Generator[Path, None, None]:
    """Provide a temporary directory cleaned up after the test."""
    with tempfile.TemporaryDirectory() as td:
        yield Path(td)


@pytest.fixture
def tmp_processed_dir(tmp_dir: Path) -> Path:
    """Create a temporary processed data directory with fake CSV splits."""
    processed = tmp_dir / "processed"
    processed.mkdir()

    # Generate fake data
    n_train, n_val, n_test = 20, 5, 5
    rng = np.random.RandomState(42)

    def _make_df(n: int) -> pd.DataFrame:
        abstracts = [f"This is a test abstract number {i} about science." for i in range(n)]
        label_choices = [
            "Computer Science",
            "Physics",
            "Mathematics",
            "Biology|Computer Science",
            "Statistics|Mathematics",
            "Economics",
            "Physics|Mathematics",
            "Electrical Engineering",
        ]
        labels = [label_choices[i % len(label_choices)] for i in range(n)]
        return pd.DataFrame({
            "id": [f"paper_{i}" for i in range(n)],
            "title": [f"Title {i}" for i in range(n)],
            "abstract": abstracts,
            "labels": labels,
        })

    _make_df(n_train).to_csv(processed / "train_split.csv", index=False)
    _make_df(n_val).to_csv(processed / "val_split.csv", index=False)
    _make_df(n_test).to_csv(processed / "test_split.csv", index=False)

    # Save label mapping
    mapping = {
        "label_to_idx": {name: i for i, name in enumerate(DOMAIN_LABELS)},
        "idx_to_label": {str(i): name for i, name in enumerate(DOMAIN_LABELS)},
        "num_labels": NUM_LABELS,
        "label_names": DOMAIN_LABELS,
    }
    with open(processed / "label_mapping.json", "w") as f:
        json.dump(mapping, f)

    return processed


# ---------------------------------------------------------------------------
# Tensor helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def dummy_batch() -> dict[str, torch.Tensor]:
    """A minimal tokenized batch (batch_size=2, seq_len=16, 8 labels)."""
    batch_size, seq_len = 2, 16
    return {
        "input_ids": torch.randint(0, 1000, (batch_size, seq_len)),
        "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
        "labels": torch.zeros(batch_size, NUM_LABELS),
    }
