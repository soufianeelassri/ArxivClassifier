"""t-SNE and UMAP embedding visualization.

Projects high-dimensional CLS token embeddings into 2D for
visual inspection of learned representations.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

try:
    import umap

    _UMAP_AVAILABLE = True
except ImportError:
    umap = None  # type: ignore[assignment]
    _UMAP_AVAILABLE = False

from src.utils.logging import get_logger

logger = get_logger(__name__)


def plot_tsne_embeddings(
    embeddings: np.ndarray,
    labels: list[list[str]],
    output_dir: str = "outputs/figures",
    perplexity: int = 30,
    n_samples: int = 2000,
    seed: int = 42,
    dpi: int = 150,
) -> str:
    """Plot t-SNE visualization of model embeddings.

    Colors points by their primary (first) domain label.

    Args:
        embeddings: Embedding array, shape (N, hidden_dim).
        labels: List of domain label lists for each sample.
        output_dir: Directory to save plot.
        perplexity: t-SNE perplexity parameter.
        n_samples: Max samples to plot (subsampled if larger).
        seed: Random seed for t-SNE and subsampling.
        dpi: Plot resolution.

    Returns:
        Path to saved plot file.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Subsample if too many points
    rng = np.random.RandomState(seed)
    if len(embeddings) > n_samples:
        indices = rng.choice(len(embeddings), size=n_samples, replace=False)
        embeddings = embeddings[indices]
        labels = [labels[i] for i in indices]

    # Use primary label for coloring
    primary_labels = [l[0] if l else "Unknown" for l in labels]
    unique_labels = sorted(set(primary_labels))

    logger.info(f"Running t-SNE on {len(embeddings)} samples...")
    tsne = TSNE(
        n_components=2,
        perplexity=min(perplexity, len(embeddings) - 1),
        random_state=seed,
        max_iter=1000,
    )
    coords = tsne.fit_transform(embeddings)

    # Plot
    fig, ax = plt.subplots(figsize=(12, 10))

    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    for i, label in enumerate(unique_labels):
        mask = [pl == label for pl in primary_labels]
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            c=[colors[i]],
            label=label,
            s=10,
            alpha=0.6,
        )

    ax.set_title("t-SNE Visualization of SciBERT Embeddings")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", markerscale=3)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    path = str(output_path / "tsne_embeddings.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved t-SNE plot: {path}")
    return path


def plot_umap_embeddings(
    embeddings: np.ndarray,
    labels: list[list[str]],
    output_dir: str = "outputs/figures",
    n_samples: int = 2000,
    seed: int = 42,
    dpi: int = 150,
) -> str:
    """Plot UMAP visualization of model embeddings.

    Requires umap-learn package. Falls back gracefully if not installed.

    Args:
        embeddings: Embedding array, shape (N, hidden_dim).
        labels: List of domain label lists for each sample.
        output_dir: Directory to save plot.
        n_samples: Max samples to plot.
        seed: Random seed.
        dpi: Plot resolution.

    Returns:
        Path to saved plot file, or empty string if umap unavailable.
    """
    if not _UMAP_AVAILABLE:
        logger.warning("umap-learn not installed, skipping UMAP plot")
        return ""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Subsample
    rng = np.random.RandomState(seed)
    if len(embeddings) > n_samples:
        indices = rng.choice(len(embeddings), size=n_samples, replace=False)
        embeddings = embeddings[indices]
        labels = [labels[i] for i in indices]

    primary_labels = [l[0] if l else "Unknown" for l in labels]
    unique_labels = sorted(set(primary_labels))

    logger.info(f"Running UMAP on {len(embeddings)} samples...")
    reducer = umap.UMAP(n_components=2, random_state=seed)
    coords = reducer.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(12, 10))
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    for i, label in enumerate(unique_labels):
        mask = [pl == label for pl in primary_labels]
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            c=[colors[i]],
            label=label,
            s=10,
            alpha=0.6,
        )

    ax.set_title("UMAP Visualization of SciBERT Embeddings")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", markerscale=3)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    path = str(output_path / "umap_embeddings.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved UMAP plot: {path}")
    return path
