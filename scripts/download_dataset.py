"""Download arXiv metadata dataset from Kaggle.

Usage:
    python scripts/download_dataset.py [--output-dir data/raw]

Requires Kaggle API credentials:
    - Set KAGGLE_USERNAME and KAGGLE_KEY environment variables, or
    - Place kaggle.json in ~/.kaggle/
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

from dotenv import load_dotenv
from kaggle.api.kaggle_api_extended import KaggleApi


def check_kaggle_credentials() -> bool:
    """Check if Kaggle API credentials are available."""
    # Check environment variables
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True

    # Check kaggle.json
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        return True

    return False


def download_arxiv_dataset(output_dir: str = "data/raw") -> Path:
    """Download the arXiv metadata dataset from Kaggle.

    Downloads the Cornell-University/arxiv dataset which contains
    metadata for ~2M+ arXiv papers in newline-delimited JSON format.

    Args:
        output_dir: Directory to save the downloaded dataset.

    Returns:
        Path to the extracted JSON file.

    Raises:
        RuntimeError: If Kaggle credentials are missing or download fails.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    json_file = output_path / "arxiv-metadata-oai-snapshot.json"

    # Check if already downloaded
    if json_file.exists():
        size_gb = json_file.stat().st_size / (1024**3)
        print(f"Dataset already exists at {json_file} ({size_gb:.1f} GB)")
        return json_file

    # Verify credentials
    if not check_kaggle_credentials():
        raise RuntimeError(
            "Kaggle API credentials not found.\n"
            "Please either:\n"
            "  1. Set KAGGLE_USERNAME and KAGGLE_KEY environment variables\n"
            "  2. Place kaggle.json in ~/.kaggle/\n"
            "See: https://www.kaggle.com/docs/api"
        )

    print("Downloading arXiv metadata dataset from Kaggle...")
    print("This may take a while (~4GB compressed)...")

    # Use Kaggle Python API to download
    try:
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(
            "Cornell-University/arxiv",
            path=str(output_path),
            force=True,
            quiet=False,
        )
    except Exception as e:
        raise RuntimeError(f"Kaggle download failed: {e}") from e

    # Extract the ZIP file
    zip_file = output_path / "arxiv.zip"
    if zip_file.exists():
        print("Extracting dataset...")
        with zipfile.ZipFile(zip_file, "r") as zf:
            zf.extractall(output_path)
        zip_file.unlink()
        print("Extraction complete.")

    if not json_file.exists():
        # Try to find the JSON file with a different name
        json_files = list(output_path.glob("*.json"))
        if json_files:
            json_file = json_files[0]
            print(f"Found JSON file: {json_file}")
        else:
            raise RuntimeError(
                f"Expected JSON file not found in {output_path}. "
                f"Contents: {list(output_path.iterdir())}"
            )

    size_gb = json_file.stat().st_size / (1024**3)
    print(f"Dataset ready at {json_file} ({size_gb:.1f} GB)")
    return json_file


def main() -> None:
    """CLI entry point for dataset download."""
    load_dotenv()

    parser = argparse.ArgumentParser(description="Download arXiv metadata from Kaggle")
    parser.add_argument(
        "--output-dir",
        default="data/raw",
        help="Output directory for raw dataset (default: data/raw)",
    )
    args = parser.parse_args()

    try:
        download_arxiv_dataset(args.output_dir)
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
