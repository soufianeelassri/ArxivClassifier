"""Tests for src.data.dataset — ArXivDataset tokenization and batching."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from src.data.dataset import ArXivDataset


@pytest.fixture
def tokenizer():
    """Load a small fast tokenizer for testing."""
    return AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased")


@pytest.fixture
def small_dataset(tokenizer, sample_abstracts, sample_binary_labels) -> ArXivDataset:
    """Create a small ArXivDataset for testing."""
    return ArXivDataset(
        texts=sample_abstracts,
        labels=sample_binary_labels,
        tokenizer=tokenizer,
        max_length=64,
    )


class TestArXivDataset:
    """Tests for the ArXivDataset class."""

    def test_length(self, small_dataset: ArXivDataset) -> None:
        assert len(small_dataset) == 5

    def test_getitem_returns_dict(self, small_dataset: ArXivDataset) -> None:
        item = small_dataset[0]
        assert isinstance(item, dict)
        assert "input_ids" in item
        assert "attention_mask" in item
        assert "labels" in item

    def test_input_ids_shape(self, small_dataset: ArXivDataset) -> None:
        item = small_dataset[0]
        assert item["input_ids"].shape == (64,)

    def test_attention_mask_shape(self, small_dataset: ArXivDataset) -> None:
        item = small_dataset[0]
        assert item["attention_mask"].shape == (64,)

    def test_labels_shape(self, small_dataset: ArXivDataset) -> None:
        item = small_dataset[0]
        assert item["labels"].shape == (8,)

    def test_input_ids_dtype(self, small_dataset: ArXivDataset) -> None:
        item = small_dataset[0]
        assert item["input_ids"].dtype == torch.long

    def test_attention_mask_dtype(self, small_dataset: ArXivDataset) -> None:
        item = small_dataset[0]
        assert item["attention_mask"].dtype == torch.long

    def test_labels_dtype(self, small_dataset: ArXivDataset) -> None:
        item = small_dataset[0]
        assert item["labels"].dtype == torch.float32

    def test_attention_mask_has_ones(self, small_dataset: ArXivDataset) -> None:
        """At least some tokens should be attended to (not all padding)."""
        item = small_dataset[0]
        assert item["attention_mask"].sum() > 0

    def test_labels_are_binary(self, small_dataset: ArXivDataset) -> None:
        item = small_dataset[0]
        unique_vals = set(item["labels"].numpy().flatten())
        assert unique_vals.issubset({0.0, 1.0})

    def test_all_items_accessible(self, small_dataset: ArXivDataset) -> None:
        for i in range(len(small_dataset)):
            item = small_dataset[i]
            assert item["input_ids"].shape == (64,)

    def test_different_max_length(self, tokenizer, sample_abstracts, sample_binary_labels) -> None:
        ds = ArXivDataset(
            texts=sample_abstracts,
            labels=sample_binary_labels,
            tokenizer=tokenizer,
            max_length=32,
        )
        item = ds[0]
        assert item["input_ids"].shape == (32,)

    def test_mismatched_lengths_raises(self, tokenizer) -> None:
        with pytest.raises(AssertionError):
            ArXivDataset(
                texts=["Hello", "World"],
                labels=np.zeros((3, 8)),  # 3 labels but 2 texts
                tokenizer=tokenizer,
                max_length=32,
            )


class TestArXivDatasetWithDataLoader:
    """Test ArXivDataset works correctly with PyTorch DataLoader."""

    def test_dataloader_batching(self, small_dataset: ArXivDataset) -> None:
        from torch.utils.data import DataLoader

        loader = DataLoader(small_dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        assert batch["input_ids"].shape == (2, 64)
        assert batch["attention_mask"].shape == (2, 64)
        assert batch["labels"].shape == (2, 8)

    def test_full_iteration(self, small_dataset: ArXivDataset) -> None:
        from torch.utils.data import DataLoader

        loader = DataLoader(small_dataset, batch_size=2, shuffle=False)
        total_samples = 0
        for batch in loader:
            total_samples += batch["input_ids"].shape[0]
        assert total_samples == 5
