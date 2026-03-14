"""Per-label threshold optimization for multi-label classification.

Instead of using a fixed 0.5 threshold for all labels, finds the
optimal threshold per label that maximizes F1 score on the validation set.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from src.utils.logging import get_logger

logger = get_logger(__name__)


class ThresholdOptimizer:
    """Find optimal per-label classification thresholds via grid search.

    Args:
        metric: Metric to optimize ("f1" supported).
        num_labels: Number of classification labels.
    """

    def __init__(self, metric: str = "f1", num_labels: int = 8) -> None:
        self.metric = metric
        self.num_labels = num_labels
        self.optimal_thresholds: np.ndarray | None = None

    def optimize(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        search_range: tuple[float, float] = (0.1, 0.9),
        step: float = 0.01,
    ) -> np.ndarray:
        """Find per-label optimal thresholds via grid search.

        For each label, sweeps threshold from search_range[0] to search_range[1]
        in increments of step, computes F1, and keeps the best.

        Args:
            y_true: Ground truth binary matrix, shape (N, num_labels).
            y_prob: Predicted probabilities, shape (N, num_labels).
            search_range: Min and max threshold to search.
            step: Threshold increment for grid search.

        Returns:
            Array of optimal thresholds, shape (num_labels,).
        """
        num_labels = y_true.shape[1]
        thresholds = np.arange(search_range[0], search_range[1] + step, step)
        optimal = np.full(num_labels, 0.5)

        for label_idx in range(num_labels):
            best_f1 = -1.0
            best_thresh = 0.5

            y_true_label = y_true[:, label_idx]

            # Skip if label has no positive samples
            if y_true_label.sum() == 0:
                continue

            for thresh in thresholds:
                y_pred_label = (y_prob[:, label_idx] >= thresh).astype(int)
                f1 = f1_score(y_true_label, y_pred_label, zero_division=0)

                if f1 > best_f1:
                    best_f1 = f1
                    best_thresh = thresh

            optimal[label_idx] = best_thresh

        self.optimal_thresholds = optimal

        logger.info("Optimized per-label thresholds:")
        for i, thresh in enumerate(optimal):
            logger.info(f"  Label {i}: {thresh:.3f}")

        return optimal

    def apply(
        self, y_prob: np.ndarray, thresholds: np.ndarray | None = None
    ) -> np.ndarray:
        """Apply thresholds to probabilities to get binary predictions.

        Args:
            y_prob: Predicted probabilities, shape (N, num_labels).
            thresholds: Per-label thresholds. Uses stored optimal if None.

        Returns:
            Binary predictions, shape (N, num_labels).
        """
        if thresholds is None:
            thresholds = self.optimal_thresholds
        if thresholds is None:
            raise RuntimeError("No thresholds available. Call optimize() first.")

        return (y_prob >= thresholds[np.newaxis, :]).astype(int)

    def save(self, path: str) -> None:
        """Save optimal thresholds to a numpy file.

        Args:
            path: Output .npy file path.
        """
        if self.optimal_thresholds is None:
            raise RuntimeError("No thresholds to save. Call optimize() first.")
        np.save(path, self.optimal_thresholds)
        logger.info(f"Thresholds saved to {path}")

    @classmethod
    def load(cls, path: str, num_labels: int = 8) -> ThresholdOptimizer:
        """Load thresholds from a numpy file.

        Args:
            path: Path to .npy file.
            num_labels: Number of labels.

        Returns:
            ThresholdOptimizer with loaded thresholds.
        """
        optimizer = cls(num_labels=num_labels)
        optimizer.optimal_thresholds = np.load(path)
        logger.info(f"Thresholds loaded from {path}")
        return optimizer
