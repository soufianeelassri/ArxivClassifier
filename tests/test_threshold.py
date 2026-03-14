"""Tests for src.evaluation.threshold — ThresholdOptimizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.evaluation.threshold import ThresholdOptimizer


@pytest.fixture
def y_true() -> np.ndarray:
    """Ground truth binary matrix (20 samples, 4 labels for simplicity)."""
    rng = np.random.RandomState(42)
    return rng.randint(0, 2, size=(20, 4))


@pytest.fixture
def y_prob(y_true: np.ndarray) -> np.ndarray:
    """Probabilities correlated with ground truth."""
    rng = np.random.RandomState(42)
    # Create probabilities that roughly correlate with true labels
    noise = rng.uniform(-0.2, 0.2, size=y_true.shape)
    probs = np.clip(y_true * 0.8 + (1 - y_true) * 0.2 + noise, 0.01, 0.99)
    return probs.astype(np.float32)


class TestThresholdOptimizer:
    """Tests for threshold optimization."""

    def test_optimize_returns_array(self, y_true: np.ndarray, y_prob: np.ndarray) -> None:
        opt = ThresholdOptimizer(num_labels=4)
        thresholds = opt.optimize(y_true, y_prob)
        assert isinstance(thresholds, np.ndarray)
        assert thresholds.shape == (4,)

    def test_thresholds_in_range(self, y_true: np.ndarray, y_prob: np.ndarray) -> None:
        opt = ThresholdOptimizer(num_labels=4)
        thresholds = opt.optimize(y_true, y_prob, search_range=(0.1, 0.9))
        assert (thresholds >= 0.1).all()
        assert (thresholds <= 0.9).all()

    def test_thresholds_stored(self, y_true: np.ndarray, y_prob: np.ndarray) -> None:
        opt = ThresholdOptimizer(num_labels=4)
        opt.optimize(y_true, y_prob)
        assert opt.optimal_thresholds is not None

    def test_apply_with_optimized(self, y_true: np.ndarray, y_prob: np.ndarray) -> None:
        opt = ThresholdOptimizer(num_labels=4)
        opt.optimize(y_true, y_prob)
        preds = opt.apply(y_prob)
        assert preds.shape == y_prob.shape
        assert set(np.unique(preds)).issubset({0, 1})

    def test_apply_with_custom_thresholds(self, y_prob: np.ndarray) -> None:
        opt = ThresholdOptimizer(num_labels=4)
        thresholds = np.array([0.5, 0.5, 0.5, 0.5])
        preds = opt.apply(y_prob, thresholds=thresholds)
        expected = (y_prob >= 0.5).astype(int)
        np.testing.assert_array_equal(preds, expected)

    def test_apply_without_optimization_raises(self) -> None:
        opt = ThresholdOptimizer(num_labels=4)
        with pytest.raises(RuntimeError, match="No thresholds"):
            opt.apply(np.random.rand(10, 4))

    def test_different_thresholds_different_predictions(
        self, y_prob: np.ndarray
    ) -> None:
        opt = ThresholdOptimizer(num_labels=4)
        low = np.array([0.1, 0.1, 0.1, 0.1])
        high = np.array([0.9, 0.9, 0.9, 0.9])
        preds_low = opt.apply(y_prob, thresholds=low)
        preds_high = opt.apply(y_prob, thresholds=high)
        assert preds_low.sum() >= preds_high.sum()

    def test_skip_labels_with_no_positives(self) -> None:
        """Labels with no positive samples should keep default 0.5 threshold."""
        opt = ThresholdOptimizer(num_labels=3)
        y_true = np.array([
            [1, 0, 0],
            [1, 0, 0],
            [0, 0, 0],
        ])
        y_prob = np.array([
            [0.9, 0.1, 0.1],
            [0.8, 0.2, 0.05],
            [0.3, 0.5, 0.8],
        ])
        thresholds = opt.optimize(y_true, y_prob)
        # Labels 1 and 2 have no positives → should be 0.5
        assert thresholds[1] == 0.5
        assert thresholds[2] == 0.5


class TestThresholdOptimizerPersistence:
    """Tests for save/load."""

    def test_save_creates_file(self, tmp_dir: Path, y_true: np.ndarray, y_prob: np.ndarray) -> None:
        opt = ThresholdOptimizer(num_labels=4)
        opt.optimize(y_true, y_prob)
        path = str(tmp_dir / "thresholds.npy")
        opt.save(path)
        assert Path(path).exists()

    def test_save_without_optimization_raises(self, tmp_dir: Path) -> None:
        opt = ThresholdOptimizer(num_labels=4)
        with pytest.raises(RuntimeError):
            opt.save(str(tmp_dir / "thresholds.npy"))

    def test_load_roundtrip(self, tmp_dir: Path, y_true: np.ndarray, y_prob: np.ndarray) -> None:
        opt = ThresholdOptimizer(num_labels=4)
        opt.optimize(y_true, y_prob)
        path = str(tmp_dir / "thresholds.npy")
        opt.save(path)

        loaded = ThresholdOptimizer.load(path, num_labels=4)
        np.testing.assert_array_almost_equal(
            loaded.optimal_thresholds, opt.optimal_thresholds
        )

    def test_loaded_optimizer_can_apply(
        self, tmp_dir: Path, y_true: np.ndarray, y_prob: np.ndarray
    ) -> None:
        opt = ThresholdOptimizer(num_labels=4)
        opt.optimize(y_true, y_prob)
        path = str(tmp_dir / "thresholds.npy")
        opt.save(path)

        loaded = ThresholdOptimizer.load(path, num_labels=4)
        preds = loaded.apply(y_prob)
        assert preds.shape == y_prob.shape
