"""Orchestrate the full data preprocessing pipeline.

Runs download + build in sequence. Convenience wrapper for the CLI.

Usage:
    python scripts/preprocess_data.py [--config configs/default.yaml] [--skip-download]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.build_dataset import build_dataset
from scripts.download_dataset import download_arxiv_dataset
from src.settings import load_config


def main() -> None:
    """Run the complete preprocessing pipeline."""
    parser = argparse.ArgumentParser(description="Full data preprocessing pipeline")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip dataset download (assumes raw data exists)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Step 1: Download
    if not args.skip_download:
        print("=" * 60)
        print("STEP 1: Downloading dataset")
        print("=" * 60)
        raw_dir = str(Path(cfg.data.raw_path).parent)
        download_arxiv_dataset(raw_dir)
    else:
        print("Skipping download (--skip-download)")

    # Step 2: Build dataset
    print()
    print("=" * 60)
    print("STEP 2: Building processed dataset")
    print("=" * 60)
    build_dataset(args.config)

    print()
    print("=" * 60)
    print("Preprocessing complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
