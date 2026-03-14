"""SciBERT classifier with interchangeable classification heads.

Main model class that combines a SciBERT (or any BERT-like) backbone
with one of four classifier heads for multi-label classification.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from transformers import AutoModel

from src.models.heads import create_head
from src.utils.logging import get_logger

logger = get_logger(__name__)


class SciBERTClassifier(nn.Module):
    """Multi-label classifier using SciBERT backbone with configurable head.

    Supports four classifier head types:
    - pooled: CLS token pooling
    - meanpool: Mean token pooling
    - attention: Learned attention pooling
    - bilstm: BiLSTM over token embeddings

    All heads output raw logits (pre-sigmoid) for BCEWithLogitsLoss.
    """

    def __init__(self, config: DictConfig) -> None:
        super().__init__()
        self.config = config

        # Load backbone
        self.backbone = AutoModel.from_pretrained(config.model.backbone)

        # Detect hidden dimension from backbone
        self._hidden_dim = self.backbone.config.hidden_size

        # Create classifier head
        head_kwargs: dict[str, Any] = {}
        if config.model.head_type == "bilstm":
            head_kwargs["lstm_hidden"] = config.model.get("bilstm_hidden", 256)
            head_kwargs["lstm_layers"] = config.model.get("bilstm_layers", 1)

        self.head = create_head(
            head_type=config.model.head_type,
            hidden_dim=self._hidden_dim,
            num_labels=config.model.num_labels,
            dropout=config.model.dropout,
            **head_kwargs,
        )

        # Loss function
        self.loss_fn = nn.BCEWithLogitsLoss()

        logger.info(
            f"SciBERTClassifier initialized: "
            f"backbone={config.model.backbone}, "
            f"head={config.model.head_type}, "
            f"num_labels={config.model.num_labels}, "
            f"hidden_dim={self._hidden_dim}"
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass through backbone and head.

        Args:
            input_ids: Token IDs, shape (batch, seq_len).
            attention_mask: Attention mask, shape (batch, seq_len).
            labels: Optional binary labels, shape (batch, num_labels).

        Returns:
            Dict with 'logits' and optionally 'loss'.
        """
        # Get transformer outputs
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hidden_states = outputs.last_hidden_state  # (batch, seq_len, hidden_dim)

        # Pass through classifier head
        logits = self.head(hidden_states, attention_mask)

        result: dict[str, torch.Tensor] = {"logits": logits}

        if labels is not None:
            loss = self.loss_fn(logits, labels.float())
            result["loss"] = loss

        return result

    def predict_proba(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Get sigmoid-activated probabilities.

        Args:
            input_ids: Token IDs, shape (batch, seq_len).
            attention_mask: Attention mask, shape (batch, seq_len).

        Returns:
            Probabilities, shape (batch, num_labels), values in [0, 1].
        """
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            return torch.sigmoid(outputs["logits"])

    def predict_labels(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        thresholds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Get binary label predictions.

        Args:
            input_ids: Token IDs, shape (batch, seq_len).
            attention_mask: Attention mask, shape (batch, seq_len).
            thresholds: Per-label thresholds, shape (num_labels,).
                        Defaults to 0.5 for all labels.

        Returns:
            Binary predictions, shape (batch, num_labels).
        """
        probs = self.predict_proba(input_ids, attention_mask)

        if thresholds is None:
            thresholds = torch.full(
                (self.config.model.num_labels,), 0.5, device=probs.device
            )

        return (probs >= thresholds.unsqueeze(0)).long()

    def get_embeddings(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Extract CLS token embeddings from backbone.

        Useful for visualization (t-SNE/UMAP) and downstream tasks.

        Args:
            input_ids: Token IDs, shape (batch, seq_len).
            attention_mask: Attention mask, shape (batch, seq_len).

        Returns:
            CLS embeddings, shape (batch, hidden_dim).
        """
        with torch.no_grad():
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            return outputs.last_hidden_state[:, 0, :]

    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters (head remains trainable)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        logger.info("Backbone parameters frozen")

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        logger.info("Backbone parameters unfrozen")

    def save(self, path: str | Path, label_mapping: dict[str, Any] | None = None) -> None:
        """Save model to directory.

        Creates:
            path/model.pt          - Model state dict
            path/config.yaml       - Full configuration
            path/label_mapping.json - Label mapping (if provided)

        Args:
            path: Directory to save model artifacts.
            label_mapping: Optional label mapping dict to save alongside.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save state dict
        torch.save(self.state_dict(), path / "model.pt")

        # Save config
        OmegaConf.save(self.config, path / "config.yaml")

        # Save label mapping
        if label_mapping is not None:
            with open(path / "label_mapping.json", "w", encoding="utf-8") as f:
                json.dump(label_mapping, f, indent=2)

        logger.info(f"Model saved to {path}")

    @classmethod
    def load(
        cls, path: str | Path, device: str = "cpu"
    ) -> SciBERTClassifier:
        """Load model from directory.

        Args:
            path: Directory containing model.pt and config.yaml.
            device: Device to load model onto.

        Returns:
            Loaded SciBERTClassifier instance.
        """
        path = Path(path)

        # Load config
        config = OmegaConf.load(path / "config.yaml")

        # Create model
        model = cls(config)

        # Load state dict
        state_dict = torch.load(path / "model.pt", map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        logger.info(f"Model loaded from {path} to {device}")
        return model

    @property
    def num_parameters(self) -> int:
        """Total number of model parameters."""
        return sum(p.numel() for p in self.parameters())

    @property
    def num_trainable_parameters(self) -> int:
        """Number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
