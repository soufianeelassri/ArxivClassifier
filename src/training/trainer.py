"""Training loop with mixed precision, gradient accumulation, and checkpointing.

The Trainer class orchestrates the full training lifecycle including:
- Multi-epoch training with validation
- Mixed precision (AMP) support
- Gradient accumulation for effective larger batch sizes
- Gradient clipping
- Backbone freeze/unfreeze scheduling
- Checkpoint save/resume
- Callback dispatch (early stopping, model saving, W&B)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.datamodule import ArXivDataModule
from src.evaluation.metrics import MetricsCalculator
from src.models.classifier import SciBERTClassifier
from src.training.callbacks import Callback
from src.training.hardware import HardwareProfile
from src.training.optimizer import build_optimizer, build_scheduler
from src.utils.io import save_json
from src.utils.logging import get_logger

logger = get_logger(__name__)


class Trainer:
    """Orchestrates model training with all bells and whistles.

    Args:
        model: SciBERT classifier model.
        config: Full project configuration.
        datamodule: Data module with train/val/test dataloaders.
        hardware_profile: Detected hardware profile.
        callbacks: List of training callbacks.
    """

    def __init__(
        self,
        model: SciBERTClassifier,
        config: DictConfig,
        datamodule: ArXivDataModule,
        hardware_profile: HardwareProfile,
        callbacks: list[Callback] | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.datamodule = datamodule
        self.device = hardware_profile.device
        self.callbacks = callbacks or []

        # Training state
        self.current_epoch: int = 0
        self.global_step: int = 0
        self.best_metric: float = 0.0
        self.should_stop: bool = False
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_f1_micro": [],
            "val_f1_macro": [],
            "learning_rate": [],
        }

        # Mixed precision
        self.use_amp = config.training.mixed_precision and self.device == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        # Metrics calculator
        self.metrics_calculator = MetricsCalculator(
            label_mapping={i: name for i, name in enumerate(datamodule.label_names)}
        )

        # Move model to device
        self.model.to(self.device)

        # Build optimizer and scheduler
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None

    def fit(self) -> dict[str, list[float]]:
        """Run the full training loop.

        Returns:
            Training history dict with metrics per epoch.
        """
        cfg = self.config.training

        # Build dataloaders
        train_loader = self.datamodule.train_dataloader(cfg.batch_size)
        val_loader = self.datamodule.val_dataloader(cfg.batch_size)

        # Calculate total training steps
        steps_per_epoch = len(train_loader) // cfg.grad_accumulation_steps
        total_steps = steps_per_epoch * cfg.epochs

        # Build optimizer and scheduler
        self.optimizer = build_optimizer(self.model, self.config)
        self.scheduler = build_scheduler(
            self.optimizer, total_steps, cfg.warmup_ratio
        )

        # Resume from checkpoint if specified
        if cfg.resume_from:
            self.load_checkpoint(cfg.resume_from)

        # Handle backbone freezing
        freeze_epochs = self.config.model.get("freeze_backbone_epochs", 0)
        if freeze_epochs > 0:
            self.model.freeze_backbone()
            logger.info(f"Backbone frozen for first {freeze_epochs} epoch(s)")

        logger.info("=" * 60)
        logger.info("Starting training")
        logger.info(f"  Epochs: {cfg.epochs}")
        logger.info(f"  Batch size: {cfg.batch_size}")
        logger.info(f"  Grad accumulation: {cfg.grad_accumulation_steps}")
        logger.info(f"  Effective batch size: {cfg.batch_size * cfg.grad_accumulation_steps}")
        logger.info(f"  Total steps: {total_steps}")
        logger.info(f"  Mixed precision: {self.use_amp}")
        logger.info(f"  Device: {self.device}")
        logger.info("=" * 60)

        train_start = time.time()

        for epoch in range(self.current_epoch, cfg.epochs):
            self.current_epoch = epoch

            # Unfreeze backbone after freeze period
            if freeze_epochs > 0 and epoch == freeze_epochs:
                self.model.unfreeze_backbone()
                # Rebuild optimizer to include backbone params with grad
                self.optimizer = build_optimizer(self.model, self.config)
                remaining_steps = steps_per_epoch * (cfg.epochs - epoch)
                self.scheduler = build_scheduler(
                    self.optimizer, remaining_steps, cfg.warmup_ratio
                )

            # Train epoch
            train_metrics = self._train_epoch(train_loader)

            # Validate epoch
            val_metrics = self._validate_epoch(val_loader)

            # Record history
            self.history["train_loss"].append(train_metrics["train_loss"])
            self.history["val_loss"].append(val_metrics["val_loss"])
            self.history["val_f1_micro"].append(val_metrics["val_f1_micro"])
            self.history["val_f1_macro"].append(val_metrics["val_f1_macro"])
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.history["learning_rate"].append(current_lr)

            # Combine metrics for callbacks
            all_metrics = {**train_metrics, **val_metrics, "lr": current_lr}

            # Log epoch summary
            logger.info(
                f"Epoch {epoch + 1}/{cfg.epochs} — "
                f"train_loss: {train_metrics['train_loss']:.4f}, "
                f"val_loss: {val_metrics['val_loss']:.4f}, "
                f"val_f1_micro: {val_metrics['val_f1_micro']:.4f}, "
                f"val_f1_macro: {val_metrics['val_f1_macro']:.4f}, "
                f"lr: {current_lr:.2e}"
            )

            # Dispatch callbacks
            for callback in self.callbacks:
                callback.on_epoch_end(self, all_metrics)

            # Check early stopping
            if self.should_stop:
                logger.info(f"Training stopped early at epoch {epoch + 1}")
                break

        train_time = time.time() - train_start
        logger.info(f"Training complete in {train_time / 60:.1f} minutes")

        # Dispatch train end callbacks
        for callback in self.callbacks:
            callback.on_train_end(self)

        # Save training history
        save_json(self.history, "outputs/logs/training_history.json")

        return self.history

    def _train_epoch(self, dataloader: DataLoader) -> dict[str, float]:
        """Run one training epoch.

        Args:
            dataloader: Training DataLoader.

        Returns:
            Dict with train_loss.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        grad_accum = self.config.training.grad_accumulation_steps

        self.optimizer.zero_grad()

        progress = tqdm(
            dataloader,
            desc=f"Epoch {self.current_epoch + 1} [Train]",
            leave=False,
        )

        for batch_idx, batch in enumerate(progress):
            # Move batch to device
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            # Forward pass with optional AMP
            if self.use_amp:
                with torch.amp.autocast("cuda"):
                    outputs = self.model(input_ids, attention_mask, labels)
                    loss = outputs["loss"] / grad_accum
                self.scaler.scale(loss).backward()
            else:
                outputs = self.model(input_ids, attention_mask, labels)
                loss = outputs["loss"] / grad_accum
                loss.backward()

            total_loss += outputs["loss"].item()
            num_batches += 1

            # Gradient accumulation step
            if (batch_idx + 1) % grad_accum == 0 or (batch_idx + 1) == len(dataloader):
                # Gradient clipping
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.max_grad_norm,
                )

                # Optimizer step
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

            # Update progress bar
            progress.set_postfix(loss=outputs["loss"].item())

        avg_loss = total_loss / max(num_batches, 1)
        return {"train_loss": avg_loss}

    @torch.no_grad()
    def _validate_epoch(self, dataloader: DataLoader) -> dict[str, float]:
        """Run one validation epoch.

        Args:
            dataloader: Validation DataLoader.

        Returns:
            Dict with val_loss, val_f1_micro, val_f1_macro, etc.
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        all_preds: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []
        all_probs: list[np.ndarray] = []

        progress = tqdm(
            dataloader,
            desc=f"Epoch {self.current_epoch + 1} [Val]",
            leave=False,
        )

        for batch in progress:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            if self.use_amp:
                with torch.amp.autocast("cuda"):
                    outputs = self.model(input_ids, attention_mask, labels)
            else:
                outputs = self.model(input_ids, attention_mask, labels)

            total_loss += outputs["loss"].item()
            num_batches += 1

            # Collect predictions
            probs = torch.sigmoid(outputs["logits"]).cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            all_probs.append(probs)
            all_preds.append(preds)
            all_labels.append(batch["labels"].numpy())

        avg_loss = total_loss / max(num_batches, 1)

        # Compute metrics
        y_true = np.concatenate(all_labels, axis=0)
        y_pred = np.concatenate(all_preds, axis=0)
        y_prob = np.concatenate(all_probs, axis=0)

        eval_result = self.metrics_calculator.compute_all(y_true, y_pred, y_prob)

        return {
            "val_loss": avg_loss,
            "val_f1_micro": eval_result.micro_f1,
            "val_f1_macro": eval_result.macro_f1,
            "val_f1_weighted": eval_result.weighted_f1,
            "val_precision_micro": eval_result.micro_precision,
            "val_recall_micro": eval_result.micro_recall,
            "val_hamming_loss": eval_result.hamming_loss,
            "val_subset_accuracy": eval_result.subset_accuracy,
        }

    def save_checkpoint(self, path: str) -> None:
        """Save full training state to checkpoint directory.

        Saves: model, optimizer, scheduler, scaler, epoch, step, best_metric, history.

        Args:
            path: Directory to save checkpoint.
        """
        ckpt_path = Path(path)
        ckpt_path.mkdir(parents=True, exist_ok=True)

        # Save model
        self.model.save(
            ckpt_path,
            label_mapping=self.datamodule.label_mapping,
        )

        # Save training state
        state = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "best_metric": self.best_metric,
            "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer else None,
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "scaler_state_dict": self.scaler.state_dict() if self.scaler else None,
            "history": self.history,
        }
        torch.save(state, ckpt_path / "training_state.pt")

        # Save config snapshot
        OmegaConf.save(self.config, ckpt_path / "config.yaml")

        logger.info(f"Checkpoint saved: {ckpt_path}")

    def load_checkpoint(self, path: str) -> None:
        """Resume training from a checkpoint.

        Restores: model weights, optimizer, scheduler, scaler, epoch, step.

        Args:
            path: Directory containing checkpoint files.
        """
        ckpt_path = Path(path)

        # Load model weights
        model_state = torch.load(
            ckpt_path / "model.pt", map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(model_state)

        # Load training state
        state_file = ckpt_path / "training_state.pt"
        if state_file.exists():
            state = torch.load(state_file, map_location=self.device, weights_only=False)
            self.current_epoch = state["epoch"] + 1  # Resume from next epoch
            self.global_step = state["global_step"]
            self.best_metric = state["best_metric"]
            self.history = state.get("history", self.history)

            if self.optimizer and state.get("optimizer_state_dict"):
                self.optimizer.load_state_dict(state["optimizer_state_dict"])
            if self.scheduler and state.get("scheduler_state_dict"):
                self.scheduler.load_state_dict(state["scheduler_state_dict"])
            if self.scaler and state.get("scaler_state_dict"):
                self.scaler.load_state_dict(state["scaler_state_dict"])

        logger.info(
            f"Checkpoint loaded from {ckpt_path}, "
            f"resuming from epoch {self.current_epoch}"
        )
