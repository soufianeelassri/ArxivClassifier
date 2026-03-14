"""Build the processed dataset: filter, map categories, sample, split.

Reads the raw arXiv JSON metadata, filters valid papers, maps categories
to coarse domains, samples ~15k papers, splits into train/val/test,
and saves CSV files plus label mapping.

Usage:
    python scripts/build_dataset.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import ast
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from src.data.label_utils import LabelEncoder
from src.data.preprocessing import (
    create_splits,
    filter_valid_papers,
    stratified_multilabel_sample,
    stream_arxiv_json,
)
from src.settings import load_config
from src.utils.io import save_csv, save_json
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


def build_dataset(config_path: str = "configs/default.yaml") -> None:
    """Build the full processed dataset from raw arXiv JSON.

    Pipeline:
    1. Stream-parse the raw JSON file
    2. Filter valid papers (non-empty abstract, valid categories)
    3. Collect into DataFrame
    4. Sample ~15k papers with stratified multi-label sampling
    5. Split into train/val/test (70/15/15)
    6. Save CSVs and label mapping

    Args:
        config_path: Path to configuration YAML file.
    """
    cfg = load_config(config_path)
    setup_logging(cfg.logging.level, cfg.logging.log_file)

    raw_path = Path(cfg.data.raw_path)
    processed_dir = Path(cfg.data.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Step 1 & 2: Stream and filter
    logger.info("Step 1/5: Streaming and filtering raw arXiv metadata...")
    start = time.time()

    records = list(
        filter_valid_papers(
            stream_arxiv_json(raw_path),
            min_abstract_length=cfg.data.min_abstract_length,
        )
    )

    elapsed = time.time() - start
    logger.info(f"Filtering complete: {len(records):,} valid papers in {elapsed:.1f}s")

    # Step 3: Convert to DataFrame
    logger.info("Step 2/5: Building DataFrame...")
    df = pd.DataFrame(records)
    logger.info(f"DataFrame shape: {df.shape}")

    # Count multi-label samples
    multi_label_count = (df["domains"].apply(len) > 1).sum()
    logger.info(
        f"Multi-label samples: {multi_label_count:,} "
        f"({multi_label_count / len(df) * 100:.1f}%)"
    )

    # Step 4: Sample
    logger.info(f"Step 3/5: Sampling {cfg.data.sample_size:,} papers...")
    df_sampled = stratified_multilabel_sample(
        df,
        n=cfg.data.sample_size,
        label_col="domains",
        seed=cfg.data.seed,
    )

    # Step 5: Split
    logger.info("Step 4/5: Splitting into train/val/test...")
    train_df, val_df, test_df = create_splits(
        df_sampled,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        seed=cfg.data.seed,
    )

    # Step 6: Save
    logger.info("Step 5/5: Saving processed files...")

    # Convert domains list to pipe-separated string for CSV storage
    for split_df in [df_sampled, train_df, val_df, test_df]:
        split_df["labels"] = split_df["domains"].apply(lambda x: "|".join(x))

    # Save full processed dataset
    save_csv(
        df_sampled[["id", "title", "abstract", "categories", "labels"]],
        processed_dir / "processed_dataset.csv",
    )

    # Save splits
    save_csv(
        train_df[["id", "title", "abstract", "categories", "labels"]],
        processed_dir / "train_split.csv",
    )
    save_csv(
        val_df[["id", "title", "abstract", "categories", "labels"]],
        processed_dir / "val_split.csv",
    )
    save_csv(
        test_df[["id", "title", "abstract", "categories", "labels"]],
        processed_dir / "test_split.csv",
    )

    # Save label mapping
    encoder = LabelEncoder()
    encoder.fit()
    encoder.save(processed_dir / "label_mapping.json")

    # Save dataset metadata
    metadata = {
        "total_raw_papers": len(records),
        "sampled_size": len(df_sampled),
        "train_size": len(train_df),
        "val_size": len(val_df),
        "test_size": len(test_df),
        "multi_label_ratio": float(
            (df_sampled["domains"].apply(len) > 1).sum() / len(df_sampled)
        ),
        "seed": cfg.data.seed,
        "min_abstract_length": cfg.data.min_abstract_length,
    }
    save_json(metadata, processed_dir / "dataset_metadata.json")

    logger.info("Dataset build complete!")
    logger.info(f"  Processed dir: {processed_dir}")
    logger.info(f"  Train: {len(train_df):,} samples")
    logger.info(f"  Val:   {len(val_df):,} samples")
    logger.info(f"  Test:  {len(test_df):,} samples")


def main() -> None:
    """CLI entry point for dataset building."""
    parser = argparse.ArgumentParser(description="Build processed arXiv dataset")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to config file (default: configs/default.yaml)",
    )
    args = parser.parse_args()

    try:
        build_dataset(args.config)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        print(
            "Have you downloaded the dataset? Run: python scripts/download_dataset.py",
            file=sys.stderr,
        )
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
