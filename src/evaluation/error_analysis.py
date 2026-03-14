"""Error analysis: false positives, false negatives, confused labels.

Generates detailed error reports showing where the model fails
and which label pairs are commonly confused.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ErrorCase:
    """A single classification error."""

    index: int
    text: str
    true_labels: list[str]
    predicted_labels: list[str]
    probabilities: dict[str, float]


@dataclass
class ErrorReport:
    """Complete error analysis report."""

    false_positives: list[ErrorCase] = field(default_factory=list)
    false_negatives: list[ErrorCase] = field(default_factory=list)
    confused_pairs: list[tuple[str, str, int]] = field(default_factory=list)
    uncertain_predictions: list[ErrorCase] = field(default_factory=list)
    total_errors: int = 0
    error_rate: float = 0.0


class ErrorAnalyzer:
    """Analyze classification errors to understand model weaknesses.

    Args:
        label_mapping: Dict mapping label index to label name.
    """

    def __init__(self, label_mapping: dict[int, str]) -> None:
        self.label_mapping = label_mapping
        self.label_names = [label_mapping[i] for i in sorted(label_mapping.keys())]

    def analyze(
        self,
        texts: list[str],
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
        top_k: int = 20,
    ) -> ErrorReport:
        """Generate comprehensive error analysis.

        Args:
            texts: List of abstract texts.
            y_true: Ground truth binary matrix, shape (N, num_labels).
            y_pred: Predicted binary matrix, shape (N, num_labels).
            y_prob: Predicted probabilities, shape (N, num_labels).
            top_k: Number of top errors to include in each category.

        Returns:
            ErrorReport with FPs, FNs, confused pairs, uncertain predictions.
        """
        report = ErrorReport()

        # Find all errors
        errors = y_true != y_pred
        report.total_errors = int(errors.sum())
        report.error_rate = report.total_errors / max(y_true.size, 1)

        # False Positives: predicted 1 but true 0, sorted by confidence (highest first)
        fp_mask = (y_pred == 1) & (y_true == 0)
        fp_indices = []
        for i in range(len(texts)):
            for j in range(len(self.label_names)):
                if fp_mask[i, j]:
                    fp_indices.append((i, j, float(y_prob[i, j])))
        fp_indices.sort(key=lambda x: x[2], reverse=True)

        seen_fp = set()
        for idx, label_idx, prob in fp_indices[:top_k * 2]:
            if idx in seen_fp:
                continue
            seen_fp.add(idx)
            if len(report.false_positives) >= top_k:
                break
            report.false_positives.append(self._make_error_case(
                idx, texts[idx], y_true[idx], y_pred[idx], y_prob[idx]
            ))

        # False Negatives: predicted 0 but true 1, sorted by missed probability (highest first)
        fn_mask = (y_pred == 0) & (y_true == 1)
        fn_indices = []
        for i in range(len(texts)):
            for j in range(len(self.label_names)):
                if fn_mask[i, j]:
                    fn_indices.append((i, j, float(y_prob[i, j])))
        fn_indices.sort(key=lambda x: x[2], reverse=True)

        seen_fn = set()
        for idx, label_idx, prob in fn_indices[:top_k * 2]:
            if idx in seen_fn:
                continue
            seen_fn.add(idx)
            if len(report.false_negatives) >= top_k:
                break
            report.false_negatives.append(self._make_error_case(
                idx, texts[idx], y_true[idx], y_pred[idx], y_prob[idx]
            ))

        # Confused label pairs: which labels are most often confused
        confusion_counter: Counter[tuple[str, str]] = Counter()
        for i in range(len(texts)):
            true_set = set(
                self.label_names[j] for j in range(len(self.label_names)) if y_true[i, j]
            )
            pred_set = set(
                self.label_names[j] for j in range(len(self.label_names)) if y_pred[i, j]
            )
            # FP labels confused with true labels
            for fp_label in pred_set - true_set:
                for true_label in true_set:
                    pair = tuple(sorted([true_label, fp_label]))
                    confusion_counter[pair] += 1

        report.confused_pairs = [
            (pair[0], pair[1], count)
            for pair, count in confusion_counter.most_common(20)
        ]

        # Uncertain predictions: max probability between 0.35 and 0.65
        for i in range(len(texts)):
            max_prob = float(y_prob[i].max())
            if 0.35 <= max_prob <= 0.65:
                report.uncertain_predictions.append(self._make_error_case(
                    i, texts[i], y_true[i], y_pred[i], y_prob[i]
                ))
                if len(report.uncertain_predictions) >= top_k:
                    break

        logger.info(
            f"Error analysis: {report.total_errors} total errors, "
            f"{len(report.false_positives)} top FPs, "
            f"{len(report.false_negatives)} top FNs, "
            f"{len(report.confused_pairs)} confused pairs, "
            f"{len(report.uncertain_predictions)} uncertain"
        )

        return report

    def _make_error_case(
        self,
        idx: int,
        text: str,
        y_true_row: np.ndarray,
        y_pred_row: np.ndarray,
        y_prob_row: np.ndarray,
    ) -> ErrorCase:
        """Create an ErrorCase from raw arrays."""
        true_labels = [
            self.label_names[j] for j in range(len(self.label_names)) if y_true_row[j]
        ]
        pred_labels = [
            self.label_names[j] for j in range(len(self.label_names)) if y_pred_row[j]
        ]
        probs = {
            self.label_names[j]: float(y_prob_row[j]) for j in range(len(self.label_names))
        }

        return ErrorCase(
            index=idx,
            text=text[:300],  # Truncate for readability
            true_labels=true_labels,
            predicted_labels=pred_labels,
            probabilities=probs,
        )

    def to_dict(self, report: ErrorReport) -> dict:
        """Convert ErrorReport to JSON-serializable dict."""
        return {
            "total_errors": report.total_errors,
            "error_rate": report.error_rate,
            "false_positives": [
                {
                    "index": e.index,
                    "text": e.text,
                    "true_labels": e.true_labels,
                    "predicted_labels": e.predicted_labels,
                    "probabilities": e.probabilities,
                }
                for e in report.false_positives
            ],
            "false_negatives": [
                {
                    "index": e.index,
                    "text": e.text,
                    "true_labels": e.true_labels,
                    "predicted_labels": e.predicted_labels,
                    "probabilities": e.probabilities,
                }
                for e in report.false_negatives
            ],
            "confused_pairs": [
                {"label_a": a, "label_b": b, "count": c}
                for a, b, c in report.confused_pairs
            ],
            "uncertain_count": len(report.uncertain_predictions),
        }
