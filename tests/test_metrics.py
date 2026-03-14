"""Tests for src.evaluation.metrics — MetricsCalculator and EvaluationResult."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import EvaluationResult, MetricsCalculator


@pytest.fixture
def calculator(label_mapping: dict[int, str]) -> MetricsCalculator:
    return MetricsCalculator(label_mapping)


@pytest.fixture
def perfect_predictions() -> tuple[np.ndarray, np.ndarray]:
    """Ground truth and perfect predictions (identical)."""
    y = np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 1],
    ])
    return y, y.copy()


@pytest.fixture
def imperfect_predictions() -> tuple[np.ndarray, np.ndarray]:
    """Ground truth and predictions with some errors."""
    y_true = np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],  # Biology
        [0, 1, 0, 0, 0, 0, 0, 0],  # CS
        [0, 0, 0, 0, 1, 1, 0, 0],  # Math + Physics
        [0, 0, 0, 0, 0, 0, 0, 1],  # Statistics
    ])
    y_pred = np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],  # Correct
        [0, 1, 0, 0, 0, 0, 0, 1],  # CS correct + FP Stats
        [0, 0, 0, 0, 1, 0, 0, 0],  # Math correct, FN Physics
        [0, 0, 0, 0, 0, 0, 0, 1],  # Correct
    ])
    return y_true, y_pred


class TestMetricsCalculator:
    """Tests for the MetricsCalculator class."""

    def test_compute_all_returns_result(
        self, calculator: MetricsCalculator, perfect_predictions: tuple
    ) -> None:
        y_true, y_pred = perfect_predictions
        result = calculator.compute_all(y_true, y_pred)
        assert isinstance(result, EvaluationResult)

    def test_perfect_predictions_f1(
        self, calculator: MetricsCalculator, perfect_predictions: tuple
    ) -> None:
        y_true, y_pred = perfect_predictions
        result = calculator.compute_all(y_true, y_pred)
        assert result.micro_f1 == 1.0
        # macro_f1 < 1.0 because unused labels get F1=0 with zero_division=0
        assert result.macro_f1 > 0.0
        assert result.weighted_f1 == 1.0

    def test_perfect_predictions_accuracy(
        self, calculator: MetricsCalculator, perfect_predictions: tuple
    ) -> None:
        y_true, y_pred = perfect_predictions
        result = calculator.compute_all(y_true, y_pred)
        assert result.subset_accuracy == 1.0
        assert result.hamming_loss == 0.0

    def test_imperfect_predictions_f1_less_than_one(
        self, calculator: MetricsCalculator, imperfect_predictions: tuple
    ) -> None:
        y_true, y_pred = imperfect_predictions
        result = calculator.compute_all(y_true, y_pred)
        assert 0 < result.micro_f1 < 1.0
        assert 0 < result.macro_f1 <= 1.0

    def test_hamming_loss_positive_for_errors(
        self, calculator: MetricsCalculator, imperfect_predictions: tuple
    ) -> None:
        y_true, y_pred = imperfect_predictions
        result = calculator.compute_all(y_true, y_pred)
        assert result.hamming_loss > 0

    def test_per_label_metrics_populated(
        self, calculator: MetricsCalculator, perfect_predictions: tuple
    ) -> None:
        y_true, y_pred = perfect_predictions
        result = calculator.compute_all(y_true, y_pred)
        assert len(result.per_label_f1) > 0
        assert len(result.per_label_precision) > 0
        assert len(result.per_label_recall) > 0

    def test_per_label_values_in_range(
        self, calculator: MetricsCalculator, imperfect_predictions: tuple
    ) -> None:
        y_true, y_pred = imperfect_predictions
        result = calculator.compute_all(y_true, y_pred)
        for val in result.per_label_f1.values():
            assert 0.0 <= val <= 1.0

    def test_classification_report_string(
        self, calculator: MetricsCalculator, perfect_predictions: tuple
    ) -> None:
        y_true, y_pred = perfect_predictions
        result = calculator.compute_all(y_true, y_pred)
        assert isinstance(result.classification_report_str, str)
        assert len(result.classification_report_str) > 0

    def test_all_zeros_predictions(self, calculator: MetricsCalculator) -> None:
        y_true = np.array([[1, 0, 0, 0, 0, 0, 0, 0]])
        y_pred = np.zeros_like(y_true)
        result = calculator.compute_all(y_true, y_pred)
        assert result.micro_f1 == 0.0
        assert result.subset_accuracy == 0.0

    def test_all_ones_predictions(self, calculator: MetricsCalculator) -> None:
        y_true = np.array([[1, 0, 0, 0, 0, 0, 0, 0]])
        y_pred = np.ones_like(y_true)
        result = calculator.compute_all(y_true, y_pred)
        # Recall should be 1.0, precision should be low
        assert result.micro_recall == 1.0
        assert result.micro_precision < 1.0


class TestMetricsCalculatorFormatting:
    """Tests for report formatting."""

    def test_format_report_contains_key_info(
        self, calculator: MetricsCalculator, perfect_predictions: tuple
    ) -> None:
        y_true, y_pred = perfect_predictions
        result = calculator.compute_all(y_true, y_pred)
        report = calculator.format_report(result)
        assert "Micro F1" in report
        assert "Macro F1" in report
        assert "Hamming Loss" in report

    def test_to_dict_serializable(
        self, calculator: MetricsCalculator, perfect_predictions: tuple
    ) -> None:
        y_true, y_pred = perfect_predictions
        result = calculator.compute_all(y_true, y_pred)
        d = calculator.to_dict(result)
        assert isinstance(d, dict)
        assert "micro_f1" in d
        assert "per_label_f1" in d
        # All values should be JSON-serializable (float or dict of floats)
        import json
        json.dumps(d)  # Should not raise
