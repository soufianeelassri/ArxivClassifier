"""Multi-label classification metrics computation.

Computes all standard multi-label metrics using sklearn and provides
structured results with per-label breakdowns.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class EvaluationResult:
    """Container for all evaluation metrics."""

    micro_f1: float = 0.0
    macro_f1: float = 0.0
    weighted_f1: float = 0.0
    micro_precision: float = 0.0
    micro_recall: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    subset_accuracy: float = 0.0
    hamming_loss: float = 0.0
    per_label_f1: dict[str, float] = field(default_factory=dict)
    per_label_precision: dict[str, float] = field(default_factory=dict)
    per_label_recall: dict[str, float] = field(default_factory=dict)
    classification_report_str: str = ""


class MetricsCalculator:
    """Computes all multi-label classification metrics.

    Args:
        label_mapping: Dict mapping label index to label name.
    """

    def __init__(self, label_mapping: dict[int, str]) -> None:
        self.label_mapping = label_mapping
        self.label_names = [label_mapping[i] for i in sorted(label_mapping.keys())]

    def compute_all(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray | None = None,
    ) -> EvaluationResult:
        """Compute all metrics in one pass.

        Args:
            y_true: Ground truth binary matrix, shape (N, num_labels).
            y_pred: Predicted binary matrix, shape (N, num_labels).
            y_prob: Predicted probabilities, shape (N, num_labels). Optional.

        Returns:
            EvaluationResult with all computed metrics.
        """
        result = EvaluationResult()

        # Global metrics
        result.micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
        result.macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        result.weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

        result.micro_precision = float(
            precision_score(y_true, y_pred, average="micro", zero_division=0)
        )
        result.micro_recall = float(
            recall_score(y_true, y_pred, average="micro", zero_division=0)
        )
        result.macro_precision = float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        )
        result.macro_recall = float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        )

        # Subset accuracy (exact match)
        result.subset_accuracy = float(accuracy_score(y_true, y_pred))

        # Hamming loss
        result.hamming_loss = float(hamming_loss(y_true, y_pred))

        # Per-label metrics
        per_label_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        per_label_prec = precision_score(y_true, y_pred, average=None, zero_division=0)
        per_label_rec = recall_score(y_true, y_pred, average=None, zero_division=0)

        for i, name in enumerate(self.label_names):
            if i < len(per_label_f1):
                result.per_label_f1[name] = float(per_label_f1[i])
                result.per_label_precision[name] = float(per_label_prec[i])
                result.per_label_recall[name] = float(per_label_rec[i])

        # Classification report
        result.classification_report_str = classification_report(
            y_true,
            y_pred,
            target_names=self.label_names,
            zero_division=0,
        )

        return result

    def format_report(self, result: EvaluationResult) -> str:
        """Format evaluation results as a readable string.

        Args:
            result: EvaluationResult to format.

        Returns:
            Formatted string report.
        """
        lines = [
            "=" * 60,
            "EVALUATION RESULTS",
            "=" * 60,
            "",
            "Global Metrics:",
            f"  Micro F1:         {result.micro_f1:.4f}",
            f"  Macro F1:         {result.macro_f1:.4f}",
            f"  Weighted F1:      {result.weighted_f1:.4f}",
            f"  Micro Precision:  {result.micro_precision:.4f}",
            f"  Micro Recall:     {result.micro_recall:.4f}",
            f"  Subset Accuracy:  {result.subset_accuracy:.4f}",
            f"  Hamming Loss:     {result.hamming_loss:.4f}",
            "",
            "Per-Label F1:",
        ]

        for name, f1 in sorted(result.per_label_f1.items()):
            prec = result.per_label_precision.get(name, 0.0)
            rec = result.per_label_recall.get(name, 0.0)
            lines.append(f"  {name:30s} F1={f1:.4f}  P={prec:.4f}  R={rec:.4f}")

        lines.extend(["", "Classification Report:", result.classification_report_str])

        return "\n".join(lines)

    def to_dict(self, result: EvaluationResult) -> dict:
        """Convert evaluation result to a JSON-serializable dict.

        Args:
            result: EvaluationResult to convert.

        Returns:
            Dictionary with all metrics.
        """
        return {
            "micro_f1": result.micro_f1,
            "macro_f1": result.macro_f1,
            "weighted_f1": result.weighted_f1,
            "micro_precision": result.micro_precision,
            "micro_recall": result.micro_recall,
            "macro_precision": result.macro_precision,
            "macro_recall": result.macro_recall,
            "subset_accuracy": result.subset_accuracy,
            "hamming_loss": result.hamming_loss,
            "per_label_f1": result.per_label_f1,
            "per_label_precision": result.per_label_precision,
            "per_label_recall": result.per_label_recall,
        }
