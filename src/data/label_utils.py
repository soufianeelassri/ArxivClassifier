"""Label encoding utilities for multi-label classification.

Provides a wrapper around sklearn's MultiLabelBinarizer with
JSON serialization for saving/loading label mappings.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer

from src.data.preprocessing import DOMAIN_LABELS
from src.utils.logging import get_logger

logger = get_logger(__name__)


class LabelEncoder:
    """Multi-label encoder with save/load support.

    Wraps sklearn's MultiLabelBinarizer to encode domain labels
    as binary vectors and provides JSON serialization.

    Example:
        encoder = LabelEncoder()
        encoder.fit(DOMAIN_LABELS)
        binary = encoder.transform([["Physics", "Mathematics"]])
        # -> array([[0, 0, 0, 0, 1, 1, 0, 0]])
        labels = encoder.inverse_transform(binary)
        # -> [["Mathematics", "Physics"]]
    """

    def __init__(self) -> None:
        self._mlb = MultiLabelBinarizer()
        self._fitted = False
        self._label_to_idx: dict[str, int] = {}
        self._idx_to_label: dict[int, str] = {}

    @property
    def num_labels(self) -> int:
        """Number of unique labels."""
        return len(self._label_to_idx)

    @property
    def label_names(self) -> list[str]:
        """Ordered list of label names."""
        return [self._idx_to_label[i] for i in range(self.num_labels)]

    def fit(self, labels: list[str] | None = None) -> LabelEncoder:
        """Fit the encoder on a fixed set of labels.

        Args:
            labels: Ordered list of all possible labels.
                    Defaults to DOMAIN_LABELS.

        Returns:
            Self for chaining.
        """
        if labels is None:
            labels = DOMAIN_LABELS

        self._mlb.fit([labels])
        self._label_to_idx = {
            label: idx for idx, label in enumerate(self._mlb.classes_)
        }
        self._idx_to_label = {idx: label for label, idx in self._label_to_idx.items()}
        self._fitted = True

        logger.info(f"LabelEncoder fitted with {self.num_labels} labels: {self.label_names}")
        return self

    def transform(self, domain_lists: list[list[str]]) -> np.ndarray:
        """Transform lists of domain labels to binary arrays.

        Args:
            domain_lists: List of lists, each containing domain name strings.

        Returns:
            Binary numpy array of shape (n_samples, num_labels).
        """
        if not self._fitted:
            raise RuntimeError("LabelEncoder not fitted. Call fit() first.")
        return self._mlb.transform(domain_lists)

    def inverse_transform(self, binary_matrix: np.ndarray) -> list[list[str]]:
        """Convert binary arrays back to lists of domain labels.

        Args:
            binary_matrix: Binary array of shape (n_samples, num_labels).

        Returns:
            List of lists of domain name strings.
        """
        if not self._fitted:
            raise RuntimeError("LabelEncoder not fitted. Call fit() first.")
        return [list(labels) for labels in self._mlb.inverse_transform(binary_matrix)]

    def get_mapping(self) -> dict[str, Any]:
        """Get the label mapping as a dictionary.

        Returns:
            Dict with 'label_to_idx' and 'idx_to_label' mappings.
        """
        return {
            "label_to_idx": self._label_to_idx,
            "idx_to_label": {str(k): v for k, v in self._idx_to_label.items()},
            "num_labels": self.num_labels,
            "label_names": self.label_names,
        }

    def save(self, path: str | Path) -> None:
        """Save label mapping to JSON.

        Args:
            path: Path to output JSON file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.get_mapping(), f, indent=2, ensure_ascii=False)
        logger.info(f"Label mapping saved to {path}")

    @classmethod
    def load(cls, path: str | Path) -> LabelEncoder:
        """Load label encoder from a saved JSON mapping.

        Args:
            path: Path to JSON mapping file.

        Returns:
            Fitted LabelEncoder instance.
        """
        with open(path, "r", encoding="utf-8") as f:
            mapping = json.load(f)

        encoder = cls()
        label_names = mapping["label_names"]
        encoder.fit(label_names)

        logger.info(f"LabelEncoder loaded from {path} with {encoder.num_labels} labels")
        return encoder
