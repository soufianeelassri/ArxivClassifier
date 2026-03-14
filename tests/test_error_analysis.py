"""Tests for src.evaluation.error_analysis — ErrorAnalyzer."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.error_analysis import ErrorAnalyzer, ErrorCase, ErrorReport


@pytest.fixture
def analyzer(label_mapping: dict[int, str]) -> ErrorAnalyzer:
    return ErrorAnalyzer(label_mapping)


@pytest.fixture
def error_scenario() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Scenario with known FP, FN, and uncertain predictions."""
    texts = [
        "A deep learning paper about computer vision and image classification.",
        "Quantum entanglement in multi-particle systems with decoherence.",
        "Convergence of gradient descent for non-convex optimization.",
        "GWAS study identifies novel genetic loci in Alzheimer's disease.",
        "Market volatility prediction using high-frequency trading data.",
    ]
    y_true = np.array([
        [0, 1, 0, 0, 0, 0, 0, 0],  # CS
        [0, 0, 0, 0, 0, 1, 0, 0],  # Physics
        [0, 0, 0, 0, 1, 0, 0, 1],  # Math + Stats
        [1, 0, 0, 0, 0, 0, 0, 0],  # Biology
        [0, 0, 1, 0, 0, 0, 1, 0],  # Econ + QFin
    ])
    y_pred = np.array([
        [0, 1, 0, 0, 0, 0, 0, 1],  # CS correct, FP: Stats
        [0, 0, 0, 0, 0, 1, 0, 0],  # Correct
        [0, 0, 0, 0, 1, 0, 0, 0],  # Math correct, FN: Stats
        [1, 0, 0, 0, 0, 0, 0, 0],  # Correct
        [0, 0, 1, 0, 0, 0, 0, 0],  # Econ correct, FN: QFin
    ])
    y_prob = np.array([
        [0.05, 0.92, 0.10, 0.08, 0.12, 0.15, 0.03, 0.78],
        [0.02, 0.08, 0.03, 0.05, 0.15, 0.95, 0.01, 0.07],
        [0.04, 0.18, 0.06, 0.12, 0.85, 0.10, 0.02, 0.38],
        [0.91, 0.06, 0.04, 0.03, 0.05, 0.08, 0.02, 0.07],
        [0.03, 0.10, 0.87, 0.05, 0.08, 0.04, 0.42, 0.15],
    ], dtype=np.float32)
    return texts, y_true, y_pred, y_prob


class TestErrorAnalyzer:
    """Tests for the ErrorAnalyzer class."""

    def test_analyze_returns_report(
        self, analyzer: ErrorAnalyzer, error_scenario: tuple
    ) -> None:
        texts, y_true, y_pred, y_prob = error_scenario
        report = analyzer.analyze(texts, y_true, y_pred, y_prob)
        assert isinstance(report, ErrorReport)

    def test_total_errors_counted(
        self, analyzer: ErrorAnalyzer, error_scenario: tuple
    ) -> None:
        texts, y_true, y_pred, y_prob = error_scenario
        report = analyzer.analyze(texts, y_true, y_pred, y_prob)
        assert report.total_errors > 0

    def test_false_positives_detected(
        self, analyzer: ErrorAnalyzer, error_scenario: tuple
    ) -> None:
        texts, y_true, y_pred, y_prob = error_scenario
        report = analyzer.analyze(texts, y_true, y_pred, y_prob)
        assert len(report.false_positives) > 0
        # FP: predicted labels that aren't in true labels
        for fp in report.false_positives:
            assert isinstance(fp, ErrorCase)
            assert isinstance(fp.predicted_labels, list)

    def test_false_negatives_detected(
        self, analyzer: ErrorAnalyzer, error_scenario: tuple
    ) -> None:
        texts, y_true, y_pred, y_prob = error_scenario
        report = analyzer.analyze(texts, y_true, y_pred, y_prob)
        assert len(report.false_negatives) > 0

    def test_confused_pairs(
        self, analyzer: ErrorAnalyzer, error_scenario: tuple
    ) -> None:
        texts, y_true, y_pred, y_prob = error_scenario
        report = analyzer.analyze(texts, y_true, y_pred, y_prob)
        # Should detect some confused pairs
        assert isinstance(report.confused_pairs, list)
        for pair in report.confused_pairs:
            assert len(pair) == 3  # (label_a, label_b, count)
            assert pair[2] > 0  # count > 0

    def test_error_rate_in_range(
        self, analyzer: ErrorAnalyzer, error_scenario: tuple
    ) -> None:
        texts, y_true, y_pred, y_prob = error_scenario
        report = analyzer.analyze(texts, y_true, y_pred, y_prob)
        assert 0 < report.error_rate < 1

    def test_error_case_text_truncated(
        self, analyzer: ErrorAnalyzer, error_scenario: tuple
    ) -> None:
        texts, y_true, y_pred, y_prob = error_scenario
        report = analyzer.analyze(texts, y_true, y_pred, y_prob)
        for case in report.false_positives + report.false_negatives:
            assert len(case.text) <= 300

    def test_error_case_probabilities(
        self, analyzer: ErrorAnalyzer, error_scenario: tuple
    ) -> None:
        texts, y_true, y_pred, y_prob = error_scenario
        report = analyzer.analyze(texts, y_true, y_pred, y_prob)
        for case in report.false_positives:
            assert isinstance(case.probabilities, dict)
            assert len(case.probabilities) == 8

    def test_perfect_predictions_no_errors(
        self, analyzer: ErrorAnalyzer
    ) -> None:
        texts = ["Abstract 1", "Abstract 2"]
        y_true = np.array([[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]])
        y_pred = y_true.copy()
        y_prob = y_true.astype(float) * 0.9 + 0.05
        report = analyzer.analyze(texts, y_true, y_pred, y_prob)
        assert report.total_errors == 0
        assert len(report.false_positives) == 0
        assert len(report.false_negatives) == 0

    def test_top_k_limits(
        self, analyzer: ErrorAnalyzer, error_scenario: tuple
    ) -> None:
        texts, y_true, y_pred, y_prob = error_scenario
        report = analyzer.analyze(texts, y_true, y_pred, y_prob, top_k=1)
        assert len(report.false_positives) <= 1
        assert len(report.false_negatives) <= 1


class TestErrorAnalyzerToDict:
    """Tests for JSON serialization."""

    def test_to_dict_structure(
        self, analyzer: ErrorAnalyzer, error_scenario: tuple
    ) -> None:
        texts, y_true, y_pred, y_prob = error_scenario
        report = analyzer.analyze(texts, y_true, y_pred, y_prob)
        d = analyzer.to_dict(report)
        assert "total_errors" in d
        assert "error_rate" in d
        assert "false_positives" in d
        assert "false_negatives" in d
        assert "confused_pairs" in d

    def test_to_dict_serializable(
        self, analyzer: ErrorAnalyzer, error_scenario: tuple
    ) -> None:
        texts, y_true, y_pred, y_prob = error_scenario
        report = analyzer.analyze(texts, y_true, y_pred, y_prob)
        d = analyzer.to_dict(report)
        import json
        json.dumps(d)  # Should not raise
