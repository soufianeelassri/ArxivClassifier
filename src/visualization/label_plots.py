"""Label distribution, co-occurrence, and confusion matrix plots."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils.logging import get_logger

logger = get_logger(__name__)


def plot_label_distribution(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_col: str = "labels",
    output_dir: str = "outputs/figures",
    dpi: int = 150,
) -> str:
    """Plot label frequency distribution across all splits.

    Args:
        train_df: Training DataFrame with pipe-separated labels column.
        val_df: Validation DataFrame.
        test_df: Test DataFrame.
        label_col: Column name containing pipe-separated labels.
        output_dir: Directory to save plot.
        dpi: Plot resolution.

    Returns:
        Path to saved plot file.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    def count_labels(df: pd.DataFrame) -> Counter:
        counter: Counter[str] = Counter()
        for labels_str in df[label_col]:
            for label in str(labels_str).split("|"):
                label = label.strip()
                if label:
                    counter[label] += 1
        return counter

    train_counts = count_labels(train_df)
    val_counts = count_labels(val_df)
    test_counts = count_labels(test_df)

    all_labels = sorted(set(train_counts) | set(val_counts) | set(test_counts))

    x = np.arange(len(all_labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, [train_counts.get(l, 0) for l in all_labels], width, label="Train", color="#2196F3")
    ax.bar(x, [val_counts.get(l, 0) for l in all_labels], width, label="Val", color="#FF9800")
    ax.bar(x + width, [test_counts.get(l, 0) for l in all_labels], width, label="Test", color="#4CAF50")

    ax.set_xlabel("Domain")
    ax.set_ylabel("Count")
    ax.set_title("Label Distribution Across Splits")
    ax.set_xticks(x)
    ax.set_xticklabels(all_labels, rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = str(output_path / "label_distribution.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved label distribution: {path}")
    return path


def plot_label_cooccurrence(
    df: pd.DataFrame,
    label_col: str = "labels",
    output_dir: str = "outputs/figures",
    dpi: int = 150,
) -> str:
    """Plot label co-occurrence heatmap.

    Shows how often pairs of labels appear together in the same sample.

    Args:
        df: DataFrame with pipe-separated labels column.
        label_col: Column name containing labels.
        output_dir: Directory to save plot.
        dpi: Plot resolution.

    Returns:
        Path to saved plot file.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Parse labels
    all_labels_list = []
    for labels_str in df[label_col]:
        labels = [l.strip() for l in str(labels_str).split("|") if l.strip()]
        all_labels_list.append(labels)

    unique_labels = sorted(set(l for labels in all_labels_list for l in labels))
    n = len(unique_labels)
    label_to_idx = {l: i for i, l in enumerate(unique_labels)}

    # Build co-occurrence matrix
    cooccurrence = np.zeros((n, n), dtype=int)
    for labels in all_labels_list:
        for i, l1 in enumerate(labels):
            for l2 in labels[i:]:
                idx1 = label_to_idx[l1]
                idx2 = label_to_idx[l2]
                cooccurrence[idx1, idx2] += 1
                if idx1 != idx2:
                    cooccurrence[idx2, idx1] += 1

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cooccurrence,
        xticklabels=unique_labels,
        yticklabels=unique_labels,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        ax=ax,
    )
    ax.set_title("Label Co-occurrence Matrix")
    plt.tight_layout()

    path = str(output_path / "label_cooccurrence.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved label co-occurrence: {path}")
    return path


def plot_per_label_metrics(
    per_label_f1: dict[str, float],
    per_label_precision: dict[str, float],
    per_label_recall: dict[str, float],
    output_dir: str = "outputs/figures",
    dpi: int = 150,
) -> str:
    """Plot per-label F1, precision, and recall as grouped bar chart.

    Args:
        per_label_f1: Dict of label name to F1 score.
        per_label_precision: Dict of label name to precision.
        per_label_recall: Dict of label name to recall.
        output_dir: Directory to save plot.
        dpi: Plot resolution.

    Returns:
        Path to saved plot file.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    labels = sorted(per_label_f1.keys())
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, [per_label_precision.get(l, 0) for l in labels], width, label="Precision", color="#2196F3")
    ax.bar(x, [per_label_recall.get(l, 0) for l in labels], width, label="Recall", color="#FF9800")
    ax.bar(x + width, [per_label_f1.get(l, 0) for l in labels], width, label="F1", color="#4CAF50")

    ax.set_xlabel("Domain")
    ax.set_ylabel("Score")
    ax.set_title("Per-Label Classification Metrics")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    path = str(output_path / "per_label_metrics.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved per-label metrics: {path}")
    return path
