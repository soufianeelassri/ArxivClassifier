"""Training callbacks: early stopping, checkpointing, W&B logging.

Callbacks are invoked by the Trainer at specific points in the
training loop (end of epoch, end of training).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    import wandb

    _WANDB_AVAILABLE = True
except ImportError:
    wandb = None  # type: ignore[assignment]
    _WANDB_AVAILABLE = False

from src.utils.logging import get_logger

if TYPE_CHECKING:
    from src.training.trainer import Trainer

logger = get_logger(__name__)


class Callback:
    """Base callback class. Override methods to hook into training events."""

    def on_epoch_end(self, trainer: Trainer, metrics: dict[str, float]) -> None:
        """Called at the end of each epoch."""
        pass

    def on_train_end(self, trainer: Trainer) -> None:
        """Called when training finishes."""
        pass


class EarlyStopping(Callback):
    """Stop training when a monitored metric stops improving.

    Args:
        patience: Number of epochs with no improvement before stopping.
        metric: Metric name to monitor.
        mode: "max" if higher is better, "min" if lower is better.
        min_delta: Minimum change to qualify as an improvement.
    """

    def __init__(
        self,
        patience: int = 3,
        metric: str = "val_f1_micro",
        mode: str = "max",
        min_delta: float = 0.001,
    ) -> None:
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.min_delta = min_delta
        self.best_value: float | None = None
        self.counter = 0

    def on_epoch_end(self, trainer: Trainer, metrics: dict[str, float]) -> None:
        current = metrics.get(self.metric)
        if current is None:
            logger.warning(f"EarlyStopping: metric '{self.metric}' not found in metrics")
            return

        if self.best_value is None:
            self.best_value = current
            return

        improved = (
            (self.mode == "max" and current > self.best_value + self.min_delta)
            or (self.mode == "min" and current < self.best_value - self.min_delta)
        )

        if improved:
            self.best_value = current
            self.counter = 0
            logger.info(
                f"EarlyStopping: {self.metric} improved to {current:.4f}"
            )
        else:
            self.counter += 1
            logger.info(
                f"EarlyStopping: no improvement for {self.counter}/{self.patience} epochs "
                f"(best={self.best_value:.4f}, current={current:.4f})"
            )
            if self.counter >= self.patience:
                trainer.should_stop = True
                logger.info(
                    f"EarlyStopping: stopping training after {self.patience} epochs "
                    f"without improvement"
                )


class ModelCheckpoint(Callback):
    """Save model checkpoints when a monitored metric improves.

    Args:
        save_dir: Directory to save checkpoints.
        metric: Metric name to monitor.
        mode: "max" if higher is better, "min" if lower is better.
        save_top_k: Number of best checkpoints to keep.
    """

    def __init__(
        self,
        save_dir: str = "outputs/checkpoints",
        metric: str = "val_f1_micro",
        mode: str = "max",
        save_top_k: int = 2,
    ) -> None:
        self.save_dir = Path(save_dir)
        self.metric = metric
        self.mode = mode
        self.save_top_k = save_top_k
        self.best_value: float | None = None
        self.checkpoints: list[tuple[float, Path]] = []

    def on_epoch_end(self, trainer: Trainer, metrics: dict[str, float]) -> None:
        current = metrics.get(self.metric)
        if current is None:
            return

        improved = (
            self.best_value is None
            or (self.mode == "max" and current > self.best_value)
            or (self.mode == "min" and current < self.best_value)
        )

        if improved:
            self.best_value = current

            # Save checkpoint
            ckpt_name = f"epoch_{trainer.current_epoch}__{self.metric}_{current:.4f}"
            ckpt_path = self.save_dir / ckpt_name
            trainer.save_checkpoint(str(ckpt_path))

            # Track checkpoints
            self.checkpoints.append((current, ckpt_path))

            # Sort and prune old checkpoints
            reverse = self.mode == "max"
            self.checkpoints.sort(key=lambda x: x[0], reverse=reverse)
            while len(self.checkpoints) > self.save_top_k:
                _, old_path = self.checkpoints.pop()
                if old_path.exists():
                    shutil.rmtree(old_path)
                    logger.info(f"Removed old checkpoint: {old_path.name}")

            # Update "best" symlink/copy
            best_path = self.save_dir / "best"
            if best_path.exists():
                shutil.rmtree(best_path)
            shutil.copytree(ckpt_path, best_path)

            logger.info(
                f"ModelCheckpoint: saved {ckpt_path.name} "
                f"({self.metric}={current:.4f})"
            )


class WandbCallback(Callback):
    """Log metrics and artifacts to Weights & Biases.

    Args:
        project: W&B project name.
        run_name: Optional run name.
        config: Full config dict to log.
    """

    def __init__(
        self,
        project: str = "arxiv-classifier",
        run_name: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.project = project
        self.run_name = run_name
        self._config = config
        self._run = None

    def _ensure_initialized(self) -> None:
        """Lazily initialize W&B run."""
        if self._run is not None:
            return

        if not _WANDB_AVAILABLE:
            logger.warning("wandb is not installed, skipping W&B logging")
            return

        try:
            self._run = wandb.init(
                project=self.project,
                name=self.run_name,
                config=self._config,
                reinit=True,
            )
            logger.info(f"W&B initialized: project={self.project}, run={self._run.name}")
        except Exception as e:
            logger.warning(f"Failed to initialize W&B: {e}")
            self._run = None

    def on_epoch_end(self, trainer: Trainer, metrics: dict[str, float]) -> None:
        self._ensure_initialized()
        if self._run is None:
            return

        wandb.log(
            {**metrics, "epoch": trainer.current_epoch},
            step=trainer.global_step,
        )

    def on_train_end(self, trainer: Trainer) -> None:
        if self._run is not None:
            wandb.finish()
            logger.info("W&B run finished")
