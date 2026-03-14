"""Model factory for creating SciBERT classifier instances from config."""

from __future__ import annotations

from omegaconf import DictConfig

from src.models.classifier import SciBERTClassifier
from src.utils.logging import get_logger

logger = get_logger(__name__)


def create_model(config: DictConfig) -> SciBERTClassifier:
    """Create a SciBERT classifier from configuration.

    This is the single entry point for model creation used by
    the CLI, trainer, and inference modules.

    Args:
        config: Full project configuration with model section.

    Returns:
        Initialized SciBERTClassifier.
    """
    model = SciBERTClassifier(config)

    logger.info(
        f"Created model: {model.num_parameters:,} total params, "
        f"{model.num_trainable_parameters:,} trainable"
    )

    return model
