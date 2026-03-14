"""Tests for src.training.callbacks — EarlyStopping and ModelCheckpoint."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.training.callbacks import Callback, EarlyStopping, ModelCheckpoint


@pytest.fixture
def mock_trainer() -> MagicMock:
    """Mock Trainer object with essential attributes."""
    trainer = MagicMock()
    trainer.should_stop = False
    trainer.current_epoch = 0
    trainer.global_step = 0
    return trainer


# ─── Base Callback ────────────────────────────────────────────────────────────


class TestCallback:
    """Tests for the base Callback class."""

    def test_on_epoch_end_noop(self, mock_trainer: MagicMock) -> None:
        cb = Callback()
        cb.on_epoch_end(mock_trainer, {})  # Should not raise

    def test_on_train_end_noop(self, mock_trainer: MagicMock) -> None:
        cb = Callback()
        cb.on_train_end(mock_trainer)  # Should not raise


# ─── EarlyStopping ────────────────────────────────────────────────────────────


class TestEarlyStopping:
    """Tests for EarlyStopping callback."""

    def test_no_stop_on_first_epoch(self, mock_trainer: MagicMock) -> None:
        es = EarlyStopping(patience=3, metric="val_f1_micro", mode="max")
        es.on_epoch_end(mock_trainer, {"val_f1_micro": 0.5})
        assert not mock_trainer.should_stop

    def test_no_stop_on_improvement(self, mock_trainer: MagicMock) -> None:
        es = EarlyStopping(patience=2, metric="val_f1_micro", mode="max")
        es.on_epoch_end(mock_trainer, {"val_f1_micro": 0.5})
        es.on_epoch_end(mock_trainer, {"val_f1_micro": 0.6})
        es.on_epoch_end(mock_trainer, {"val_f1_micro": 0.7})
        assert not mock_trainer.should_stop

    def test_stop_after_patience_exhausted(self, mock_trainer: MagicMock) -> None:
        es = EarlyStopping(patience=2, metric="val_f1_micro", mode="max", min_delta=0.0)
        es.on_epoch_end(mock_trainer, {"val_f1_micro": 0.7})
        es.on_epoch_end(mock_trainer, {"val_f1_micro": 0.6})  # No improvement
        es.on_epoch_end(mock_trainer, {"val_f1_micro": 0.6})  # No improvement
        es.on_epoch_end(mock_trainer, {"val_f1_micro": 0.6})  # Patience exhausted
        assert mock_trainer.should_stop

    def test_counter_resets_on_improvement(self, mock_trainer: MagicMock) -> None:
        es = EarlyStopping(patience=2, metric="val_f1_micro", mode="max", min_delta=0.0)
        es.on_epoch_end(mock_trainer, {"val_f1_micro": 0.5})
        es.on_epoch_end(mock_trainer, {"val_f1_micro": 0.4})  # counter=1
        es.on_epoch_end(mock_trainer, {"val_f1_micro": 0.6})  # improvement, counter=0
        es.on_epoch_end(mock_trainer, {"val_f1_micro": 0.5})  # counter=1
        assert not mock_trainer.should_stop  # Not yet at patience=2

    def test_min_mode(self, mock_trainer: MagicMock) -> None:
        es = EarlyStopping(patience=2, metric="val_loss", mode="min", min_delta=0.0)
        es.on_epoch_end(mock_trainer, {"val_loss": 0.5})
        es.on_epoch_end(mock_trainer, {"val_loss": 0.4})  # Improvement (lower)
        assert not mock_trainer.should_stop

    def test_missing_metric_no_crash(self, mock_trainer: MagicMock) -> None:
        es = EarlyStopping(patience=2, metric="val_f1_micro", mode="max")
        es.on_epoch_end(mock_trainer, {"other_metric": 0.5})
        assert not mock_trainer.should_stop

    def test_min_delta_threshold(self, mock_trainer: MagicMock) -> None:
        es = EarlyStopping(patience=2, metric="val_f1_micro", mode="max", min_delta=0.01)
        es.on_epoch_end(mock_trainer, {"val_f1_micro": 0.500})
        es.on_epoch_end(mock_trainer, {"val_f1_micro": 0.505})  # Below min_delta
        assert es.counter == 1  # Not counted as improvement


# ─── ModelCheckpoint ──────────────────────────────────────────────────────────


class TestModelCheckpoint:
    """Tests for ModelCheckpoint callback."""

    def test_saves_on_improvement(self, mock_trainer: MagicMock, tmp_dir: Path) -> None:
        ckpt = ModelCheckpoint(
            save_dir=str(tmp_dir), metric="val_f1_micro", mode="max"
        )
        mock_trainer.current_epoch = 1
        # save_checkpoint must create the directory so copytree can work
        mock_trainer.save_checkpoint.side_effect = lambda path: Path(path).mkdir(parents=True, exist_ok=True)
        ckpt.on_epoch_end(mock_trainer, {"val_f1_micro": 0.5})
        mock_trainer.save_checkpoint.assert_called_once()

    def test_does_not_save_without_improvement(
        self, mock_trainer: MagicMock, tmp_dir: Path
    ) -> None:
        ckpt = ModelCheckpoint(
            save_dir=str(tmp_dir), metric="val_f1_micro", mode="max"
        )
        mock_trainer.current_epoch = 1
        mock_trainer.save_checkpoint.side_effect = lambda path: Path(path).mkdir(parents=True, exist_ok=True)
        ckpt.on_epoch_end(mock_trainer, {"val_f1_micro": 0.5})
        mock_trainer.save_checkpoint.reset_mock()

        mock_trainer.current_epoch = 2
        ckpt.on_epoch_end(mock_trainer, {"val_f1_micro": 0.4})  # Worse
        mock_trainer.save_checkpoint.assert_not_called()

    def test_missing_metric_no_crash(
        self, mock_trainer: MagicMock, tmp_dir: Path
    ) -> None:
        ckpt = ModelCheckpoint(
            save_dir=str(tmp_dir), metric="val_f1_micro", mode="max"
        )
        ckpt.on_epoch_end(mock_trainer, {"other": 0.5})
        mock_trainer.save_checkpoint.assert_not_called()

    def test_tracks_best_value(
        self, mock_trainer: MagicMock, tmp_dir: Path
    ) -> None:
        ckpt = ModelCheckpoint(
            save_dir=str(tmp_dir), metric="val_f1_micro", mode="max"
        )
        mock_trainer.save_checkpoint.side_effect = lambda path: Path(path).mkdir(parents=True, exist_ok=True)
        mock_trainer.current_epoch = 1
        ckpt.on_epoch_end(mock_trainer, {"val_f1_micro": 0.5})
        assert ckpt.best_value == 0.5

        mock_trainer.current_epoch = 2
        ckpt.on_epoch_end(mock_trainer, {"val_f1_micro": 0.7})
        assert ckpt.best_value == 0.7
