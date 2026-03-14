"""PyTorch Dataset for arXiv article abstracts.

Tokenizes abstracts on-the-fly in __getitem__ to keep memory usage low.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


class ArXivDataset(Dataset):
    """PyTorch Dataset for multi-label arXiv abstract classification.

    Tokenizes text in __getitem__ rather than pre-caching to minimize
    memory usage. Each sample returns input_ids, attention_mask, and
    binary label vector.

    Args:
        texts: List of abstract strings.
        labels: Binary label array of shape (n_samples, num_labels).
        tokenizer: HuggingFace tokenizer instance.
        max_length: Maximum token sequence length.
    """

    def __init__(
        self,
        texts: list[str],
        labels: np.ndarray,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 512,
    ) -> None:
        assert len(texts) == len(labels), (
            f"Texts ({len(texts)}) and labels ({len(labels)}) must have same length"
        )
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Get a single tokenized sample.

        Returns:
            Dict with keys:
                input_ids: (max_length,) token IDs
                attention_mask: (max_length,) binary mask
                labels: (num_labels,) binary label vector
        """
        text = self.texts[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float32),
        }
