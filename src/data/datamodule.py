"""Data module managing train/val/test splits and DataLoader creation.

Central data lifecycle manager that loads CSVs, creates datasets,
and provides DataLoaders for training, validation, and testing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data.dataset import ArXivDataset
from src.data.label_utils import LabelEncoder
from src.utils.logging import get_logger

logger = get_logger(__name__)


class ArXivDataModule:
    """Manages all data operations for the arXiv classifier.

    Loads processed CSV files, creates tokenizer, encodes labels,
    and provides DataLoader instances for each split.

    Args:
        config: Full project configuration.
    """

    def __init__(self, config: DictConfig) -> None:
        self.config = config
        self.tokenizer: AutoTokenizer | None = None
        self.label_encoder: LabelEncoder | None = None

        self.train_dataset: ArXivDataset | None = None
        self.val_dataset: ArXivDataset | None = None
        self.test_dataset: ArXivDataset | None = None

        self._train_df: pd.DataFrame | None = None
        self._val_df: pd.DataFrame | None = None
        self._test_df: pd.DataFrame | None = None

    def setup(self) -> None:
        """Load data, create tokenizer, and build datasets.

        Must be called before accessing datasets or dataloaders.
        """
        processed_dir = Path(self.config.data.processed_dir)

        # Load tokenizer
        logger.info(f"Loading tokenizer: {self.config.model.backbone}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model.backbone)

        # Load label encoder
        label_mapping_path = processed_dir / "label_mapping.json"
        if label_mapping_path.exists():
            self.label_encoder = LabelEncoder.load(label_mapping_path)
        else:
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit()

        # Load CSV splits
        logger.info("Loading data splits...")
        self._train_df = pd.read_csv(processed_dir / "train_split.csv")
        self._val_df = pd.read_csv(processed_dir / "val_split.csv")
        self._test_df = pd.read_csv(processed_dir / "test_split.csv")

        logger.info(
            f"Loaded splits — train: {len(self._train_df)}, "
            f"val: {len(self._val_df)}, test: {len(self._test_df)}"
        )

        # Create datasets
        self.train_dataset = self._create_dataset(self._train_df)
        self.val_dataset = self._create_dataset(self._val_df)
        self.test_dataset = self._create_dataset(self._test_df)

    def _create_dataset(self, df: pd.DataFrame) -> ArXivDataset:
        """Create an ArXivDataset from a DataFrame.

        Args:
            df: DataFrame with 'abstract' and 'labels' columns.

        Returns:
            ArXivDataset instance.
        """
        texts = df["abstract"].tolist()

        # Parse pipe-separated labels and encode as binary vectors
        domain_lists = [labels.split("|") for labels in df["labels"].tolist()]
        label_matrix = self.label_encoder.transform(domain_lists)

        return ArXivDataset(
            texts=texts,
            labels=label_matrix,
            tokenizer=self.tokenizer,
            max_length=self.config.data.max_seq_length,
        )

    def train_dataloader(self, batch_size: int | None = None) -> DataLoader:
        """Create training DataLoader.

        Args:
            batch_size: Override batch size. Defaults to config value.

        Returns:
            DataLoader for training split.
        """
        bs = batch_size or self.config.training.batch_size
        return DataLoader(
            self.train_dataset,
            batch_size=bs,
            shuffle=True,
            num_workers=self.config.data.num_workers,
            pin_memory=True,
            drop_last=False,
        )

    def val_dataloader(self, batch_size: int | None = None) -> DataLoader:
        """Create validation DataLoader.

        Args:
            batch_size: Override batch size. Defaults to config value.

        Returns:
            DataLoader for validation split.
        """
        bs = batch_size or self.config.training.batch_size
        return DataLoader(
            self.val_dataset,
            batch_size=bs,
            shuffle=False,
            num_workers=self.config.data.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self, batch_size: int | None = None) -> DataLoader:
        """Create test DataLoader.

        Args:
            batch_size: Override batch size. Defaults to config value.

        Returns:
            DataLoader for test split.
        """
        bs = batch_size or self.config.training.batch_size
        return DataLoader(
            self.test_dataset,
            batch_size=bs,
            shuffle=False,
            num_workers=self.config.data.num_workers,
            pin_memory=True,
        )

    @property
    def num_labels(self) -> int:
        """Number of classification labels."""
        return self.label_encoder.num_labels

    @property
    def label_names(self) -> list[str]:
        """Ordered list of label names."""
        return self.label_encoder.label_names

    @property
    def label_mapping(self) -> dict:
        """Label mapping dictionary."""
        return self.label_encoder.get_mapping()

    def get_split_df(self, split: str) -> pd.DataFrame:
        """Get the raw DataFrame for a given split.

        Args:
            split: One of "train", "val", "test".

        Returns:
            DataFrame for the requested split.
        """
        mapping = {
            "train": self._train_df,
            "val": self._val_df,
            "test": self._test_df,
        }
        if split not in mapping:
            raise ValueError(f"Unknown split '{split}'. Choose from: {list(mapping.keys())}")
        return mapping[split]
