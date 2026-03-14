"""arXiv metadata preprocessing: category mapping, filtering, sampling.

Handles the transformation from raw arXiv JSON metadata to a clean,
sampled, multi-label dataset ready for training.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Generator

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.logging import get_logger

logger = get_logger(__name__)

# ─── Category Mapping ────────────────────────────────────────────────────────

# Maps arXiv category prefixes to coarse scientific domains.
# Physics has many top-level categories that don't follow the "prefix." pattern.
ARXIV_COARSE_MAP: dict[str, str] = {
    "cs.": "Computer Science",
    "eess.": "Electrical Engineering",
    "math.": "Mathematics",
    "stat.": "Statistics",
    "q-bio.": "Biology",
    "q-fin.": "Quantitative Finance",
    "econ.": "Economics",
}

# Physics top-level categories (no dot prefix pattern)
PHYSICS_CATEGORIES: set[str] = {
    "astro-ph", "cond-mat", "gr-qc", "hep-ex", "hep-lat", "hep-ph", "hep-th",
    "math-ph", "nlin", "nucl-ex", "nucl-th", "physics", "quant-ph",
}

# All valid domain labels
DOMAIN_LABELS: list[str] = sorted([
    "Biology",
    "Computer Science",
    "Economics",
    "Electrical Engineering",
    "Mathematics",
    "Physics",
    "Quantitative Finance",
    "Statistics",
])


def map_categories(raw_categories: str) -> list[str]:
    """Map raw arXiv category string to coarse domain labels.

    Args:
        raw_categories: Space-separated arXiv categories, e.g. "cs.CV cs.LG stat.ML".

    Returns:
        Sorted, deduplicated list of coarse domains.
        E.g. ["Computer Science", "Statistics"].
    """
    categories = raw_categories.strip().split()
    domains: set[str] = set()

    for cat in categories:
        mapped = False

        # Check prefix-based mapping (cs., math., etc.)
        for prefix, domain in ARXIV_COARSE_MAP.items():
            if cat.startswith(prefix):
                domains.add(domain)
                mapped = True
                break

        if not mapped:
            # Check physics categories (top-level or with subcategory)
            cat_base = cat.split(".")[0]
            if cat_base in PHYSICS_CATEGORIES:
                domains.add("Physics")

    return sorted(domains)


# ─── Text Cleaning ────────────────────────────────────────────────────────────

# Pattern to remove simple LaTeX commands
_LATEX_CMD_PATTERN = re.compile(r"\\[a-zA-Z]+\{([^}]*)\}")
_LATEX_SPECIAL_PATTERN = re.compile(r"\\[a-zA-Z]+")
_MULTI_SPACE_PATTERN = re.compile(r"\s+")


def clean_abstract(text: str) -> str:
    """Clean an abstract: normalize unicode, remove LaTeX, clean whitespace.

    Args:
        text: Raw abstract text.

    Returns:
        Cleaned abstract string.
    """
    # Normalize unicode
    text = unicodedata.normalize("NFKD", text)

    # Replace common LaTeX with content: \\textbf{word} -> word
    text = _LATEX_CMD_PATTERN.sub(r"\1", text)

    # Remove remaining LaTeX commands
    text = _LATEX_SPECIAL_PATTERN.sub(" ", text)

    # Remove dollar signs (inline math delimiters)
    text = text.replace("$", "")

    # Normalize whitespace
    text = _MULTI_SPACE_PATTERN.sub(" ", text).strip()

    return text


# ─── Filtering ────────────────────────────────────────────────────────────────


def filter_valid_papers(
    records: Generator[dict[str, Any], None, None] | list[dict[str, Any]],
    min_abstract_length: int = 50,
) -> Generator[dict[str, Any], None, None]:
    """Filter and transform raw arXiv records into valid samples.

    Yields papers that have:
    - Non-empty abstract above minimum length
    - At least one mappable category
    - Not withdrawn

    Each yielded record has keys: id, title, abstract, categories, domains.

    Args:
        records: Iterable of raw arXiv JSON records.
        min_abstract_length: Minimum character count for abstract.

    Yields:
        Filtered and transformed paper records.
    """
    seen_ids: set[str] = set()
    total = 0
    filtered = 0

    for record in records:
        total += 1

        # Skip if no abstract or too short
        abstract = record.get("abstract", "").strip()
        if len(abstract) < min_abstract_length:
            continue

        # Skip withdrawn papers
        if "withdrawn" in abstract.lower()[:50]:
            continue

        # Skip duplicates
        paper_id = record.get("id", "")
        if paper_id in seen_ids:
            continue
        seen_ids.add(paper_id)

        # Map categories
        raw_cats = record.get("categories", "")
        domains = map_categories(raw_cats)
        if not domains:
            continue

        # Clean the abstract
        cleaned_abstract = clean_abstract(abstract)
        if len(cleaned_abstract) < min_abstract_length:
            continue

        filtered += 1
        yield {
            "id": paper_id,
            "title": record.get("title", "").strip().replace("\n", " "),
            "abstract": cleaned_abstract,
            "categories": raw_cats,
            "domains": domains,
        }

    logger.info(f"Filtered {filtered}/{total} papers ({filtered / max(total, 1) * 100:.1f}%)")


# ─── Sampling ─────────────────────────────────────────────────────────────────


def stratified_multilabel_sample(
    df: pd.DataFrame,
    n: int = 15000,
    label_col: str = "domains",
    seed: int = 42,
    min_per_label: int = 200,
) -> pd.DataFrame:
    """Sample n papers preserving approximate domain distribution.

    Uses an iterative approach:
    1. First ensures minimum representation for each label.
    2. Then fills remaining quota proportionally.

    Args:
        df: DataFrame with a list-valued label column.
        n: Target sample size.
        label_col: Column containing list of domain labels.
        seed: Random seed.
        min_per_label: Minimum samples per label.

    Returns:
        Sampled DataFrame with approximately n rows.
    """
    rng = np.random.RandomState(seed)

    if len(df) <= n:
        logger.warning(f"Dataset size ({len(df)}) <= target ({n}), returning all data.")
        return df.copy()

    # Explode labels to count per-domain distribution
    label_counts: Counter[str] = Counter()
    for domains in df[label_col]:
        for d in domains:
            label_counts[d] += 1

    all_labels = sorted(label_counts.keys())
    logger.info(f"Label distribution before sampling: {dict(label_counts)}")

    # Phase 1: Ensure minimum representation for rare labels
    selected_indices: set[int] = set()

    for label in all_labels:
        label_mask = df[label_col].apply(lambda x, _label=label: _label in x)
        label_indices = df.index[label_mask].tolist()
        current_count = sum(
            1 for idx in selected_indices if label in df.loc[idx, label_col]
        )

        if current_count < min_per_label:
            needed = min_per_label - current_count
            available = [i for i in label_indices if i not in selected_indices]
            if available:
                pick = min(needed, len(available))
                chosen = rng.choice(available, size=pick, replace=False)
                selected_indices.update(chosen.tolist())

    # Phase 2: Fill remaining quota with proportional sampling
    remaining = n - len(selected_indices)
    if remaining > 0:
        available_indices = [i for i in df.index if i not in selected_indices]
        if available_indices:
            pick = min(remaining, len(available_indices))
            chosen = rng.choice(available_indices, size=pick, replace=False)
            selected_indices.update(chosen.tolist())

    result = df.loc[sorted(selected_indices)].copy().reset_index(drop=True)

    # Log final distribution
    final_counts: Counter[str] = Counter()
    for domains in result[label_col]:
        for d in domains:
            final_counts[d] += 1
    logger.info(
        f"Label distribution after sampling ({len(result)} samples): {dict(final_counts)}"
    )

    return result


# ─── Splitting ────────────────────────────────────────────────────────────────


def create_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train/val/test preserving multi-label distribution.

    Uses stratified splitting based on the primary (first) domain label.

    Args:
        df: Full dataset DataFrame.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation. Test = 1 - train - val.
        seed: Random seed.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    # Create a stratification key from the primary (first) domain
    df = df.copy()
    df["_strat_key"] = df["domains"].apply(lambda x: x[0] if x else "Unknown")

    # First split: train vs (val + test)
    val_test_ratio = 1.0 - train_ratio
    train_df, val_test_df = train_test_split(
        df,
        test_size=val_test_ratio,
        random_state=seed,
        stratify=df["_strat_key"],
    )

    # Second split: val vs test
    test_ratio_adjusted = (1.0 - train_ratio - val_ratio) / val_test_ratio
    val_df, test_df = train_test_split(
        val_test_df,
        test_size=test_ratio_adjusted,
        random_state=seed,
        stratify=val_test_df["_strat_key"],
    )

    # Drop helper column and reset indices
    for split_df in [train_df, val_df, test_df]:
        split_df.drop(columns=["_strat_key"], inplace=True)

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    logger.info(
        f"Split sizes — train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}"
    )

    return train_df, val_df, test_df


# ─── JSON Streaming ──────────────────────────────────────────────────────────


def stream_arxiv_json(
    path: str | Path,
) -> Generator[dict[str, Any], None, None]:
    """Stream-parse the arXiv metadata JSON file line by line.

    The Kaggle arXiv dataset is a newline-delimited JSON file where each
    line is a complete JSON object. This avoids loading the entire ~4GB
    file into memory.

    Args:
        path: Path to the arxiv-metadata-oai-snapshot.json file.

    Yields:
        Individual paper records as dictionaries.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"arXiv metadata file not found: {path}")

    logger.info(f"Streaming arXiv metadata from {path}")
    count = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                count += 1
                if count % 100_000 == 0:
                    logger.info(f"  Processed {count:,} records...")
                yield record
            except json.JSONDecodeError:
                continue

    logger.info(f"Total records streamed: {count:,}")
