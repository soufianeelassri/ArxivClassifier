"""Training loss and metric curves visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from src.utils.logging import get_logger

logger = get_logger(__name__)


def plot_training_curves(
    history: dict[str, list[float]],
    output_dir: str = "outputs/figures",
    dpi: int = 150,
) -> list[str]:
    """Plot training loss and F1 curves over epochs.

    Generates two subplots:
    1. Train/val loss over epochs
    2. Validation F1 (micro and macro) over epochs

    Args:
        history: Training history dict with keys like train_loss, val_loss, etc.
        output_dir: Directory to save plot.
        dpi: Plot resolution.

    Returns:
        List of saved file paths.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    saved_files = []

    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    if not epochs:
        logger.warning("No training history to plot")
        return saved_files

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    ax = axes[0]
    if "train_loss" in history:
        ax.plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=4)
    if "val_loss" in history:
        ax.plot(epochs, history["val_loss"], "r-o", label="Val Loss", markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # F1 curves
    ax = axes[1]
    if "val_f1_micro" in history:
        ax.plot(epochs, history["val_f1_micro"], "g-o", label="Micro F1", markersize=4)
    if "val_f1_macro" in history:
        ax.plot(epochs, history["val_f1_macro"], "m-o", label="Macro F1", markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("F1 Score")
    ax.set_title("Validation F1 Scores")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    path = str(output_path / "training_curves.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(path)
    logger.info(f"Saved training curves: {path}")

    # Learning rate curve
    if "learning_rate" in history and history["learning_rate"]:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(epochs, history["learning_rate"], "c-o", markersize=4)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Learning Rate Schedule")
        ax.grid(True, alpha=0.3)
        ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))
        plt.tight_layout()
        path = str(output_path / "learning_rate.png")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved_files.append(path)

    return saved_files
