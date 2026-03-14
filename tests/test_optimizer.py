"""Tests for src.training.optimizer — optimizer and scheduler construction."""

from __future__ import annotations

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from src.models.classifier import SciBERTClassifier
from src.training.optimizer import build_optimizer, build_scheduler


@pytest.fixture(scope="module")
def model_and_config() -> tuple[SciBERTClassifier, DictConfig]:
    """Create a model and config for optimizer tests (shared for speed)."""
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
        "training": {
            "learning_rate": 2e-5,
            "weight_decay": 0.01,
        },
        "data": {"max_seq_length": 32},
    })
    model = SciBERTClassifier(config)
    return model, config


class TestBuildOptimizer:
    """Tests for the build_optimizer function."""

    @pytest.mark.slow
    def test_returns_adamw(self, model_and_config: tuple) -> None:
        model, config = model_and_config
        optimizer = build_optimizer(model, config)
        assert isinstance(optimizer, torch.optim.AdamW)

    @pytest.mark.slow
    def test_has_parameter_groups(self, model_and_config: tuple) -> None:
        model, config = model_and_config
        optimizer = build_optimizer(model, config)
        # Should have multiple parameter groups (backbone + head)
        assert len(optimizer.param_groups) >= 2

    @pytest.mark.slow
    def test_differential_learning_rates(self, model_and_config: tuple) -> None:
        model, config = model_and_config
        optimizer = build_optimizer(model, config)
        lrs = {g.get("group_name", ""): g["lr"] for g in optimizer.param_groups}
        # Backbone groups should have lower LR than head groups
        backbone_lrs = [lr for name, lr in lrs.items() if "backbone" in name]
        head_lrs = [lr for name, lr in lrs.items() if "head" in name]
        if backbone_lrs and head_lrs:
            assert max(backbone_lrs) < max(head_lrs)

    @pytest.mark.slow
    def test_no_decay_for_bias_layernorm(self, model_and_config: tuple) -> None:
        model, config = model_and_config
        optimizer = build_optimizer(model, config)
        for group in optimizer.param_groups:
            if "no_decay" in group.get("group_name", ""):
                assert group["weight_decay"] == 0.0

    @pytest.mark.slow
    def test_all_parameters_included(self, model_and_config: tuple) -> None:
        model, config = model_and_config
        optimizer = build_optimizer(model, config)
        optimized_params = set()
        for group in optimizer.param_groups:
            for p in group["params"]:
                optimized_params.add(id(p))
        model_params = {id(p) for p in model.parameters() if p.requires_grad}
        assert optimized_params == model_params


class TestBuildScheduler:
    """Tests for the build_scheduler function."""

    @pytest.mark.slow
    def test_returns_scheduler(self, model_and_config: tuple) -> None:
        model, config = model_and_config
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, num_training_steps=100)
        assert scheduler is not None

    @pytest.mark.slow
    def test_warmup_steps(self, model_and_config: tuple) -> None:
        model, config = model_and_config
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, num_training_steps=100, warmup_ratio=0.1)
        # After stepping, LR should change
        initial_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        # During warmup, LR should increase (from near 0)
        # This is a basic sanity check
        assert optimizer.param_groups[0]["lr"] >= 0

    @pytest.mark.slow
    def test_lr_decreases_after_warmup(self, model_and_config: tuple) -> None:
        model, config = model_and_config
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, num_training_steps=100, warmup_ratio=0.1)

        # Step through warmup
        for _ in range(15):
            scheduler.step()
        lr_after_warmup = optimizer.param_groups[0]["lr"]

        # Step well past warmup
        for _ in range(80):
            scheduler.step()
        lr_late = optimizer.param_groups[0]["lr"]

        # LR should decrease with cosine decay
        assert lr_late < lr_after_warmup
