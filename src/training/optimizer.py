"""Optimizer and learning rate scheduler construction.

Implements differential learning rates (backbone vs head) and
linear warmup with cosine decay scheduling.
"""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from transformers import get_cosine_schedule_with_warmup

from src.models.classifier import SciBERTClassifier
from src.utils.logging import get_logger

logger = get_logger(__name__)


def build_optimizer(
    model: SciBERTClassifier,
    config: DictConfig,
) -> torch.optim.AdamW:
    """Create AdamW optimizer with differential learning rates.

    The backbone gets lr * 0.1 while the head gets the full lr.
    Bias and LayerNorm parameters are excluded from weight decay.

    Args:
        model: SciBERT classifier model.
        config: Training configuration.

    Returns:
        Configured AdamW optimizer.
    """
    lr = config.training.learning_rate
    weight_decay = config.training.weight_decay

    # Separate parameters into groups
    no_decay = {"bias", "LayerNorm.weight", "LayerNorm.bias"}

    # Backbone parameters with lower LR
    backbone_decay = []
    backbone_no_decay = []
    for name, param in model.backbone.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in no_decay):
            backbone_no_decay.append(param)
        else:
            backbone_decay.append(param)

    # Head parameters with full LR
    head_decay = []
    head_no_decay = []
    for name, param in model.head.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in no_decay):
            head_no_decay.append(param)
        else:
            head_decay.append(param)

    param_groups = [
        {
            "params": backbone_decay,
            "lr": lr * 0.1,
            "weight_decay": weight_decay,
            "group_name": "backbone_decay",
        },
        {
            "params": backbone_no_decay,
            "lr": lr * 0.1,
            "weight_decay": 0.0,
            "group_name": "backbone_no_decay",
        },
        {
            "params": head_decay,
            "lr": lr,
            "weight_decay": weight_decay,
            "group_name": "head_decay",
        },
        {
            "params": head_no_decay,
            "lr": lr,
            "weight_decay": 0.0,
            "group_name": "head_no_decay",
        },
    ]

    # Filter out empty groups
    param_groups = [g for g in param_groups if len(g["params"]) > 0]

    optimizer = torch.optim.AdamW(param_groups)

    # Log parameter counts per group
    for group in param_groups:
        n_params = sum(p.numel() for p in group["params"])
        logger.info(
            f"  Optimizer group '{group['group_name']}': "
            f"{n_params:,} params, lr={group['lr']:.2e}, wd={group['weight_decay']}"
        )

    return optimizer


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    num_training_steps: int,
    warmup_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Create linear warmup + cosine decay scheduler.

    Args:
        optimizer: Optimizer instance.
        num_training_steps: Total number of training steps.
        warmup_ratio: Fraction of total steps for linear warmup.

    Returns:
        Configured LR scheduler.
    """
    num_warmup_steps = int(num_training_steps * warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    logger.info(
        f"Scheduler: cosine warmup, "
        f"{num_warmup_steps} warmup steps / {num_training_steps} total steps"
    )

    return scheduler
