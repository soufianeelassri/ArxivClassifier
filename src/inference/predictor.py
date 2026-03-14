"""Single-text and batch prediction using a trained SciBERT model.

Provides the main inference API for classifying scientific abstracts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from src.data.preprocessing import DOMAIN_LABELS
from src.models.classifier import SciBERTClassifier
from src.utils.logging import get_logger

logger = get_logger(__name__)


class Predictor:
    """Load a trained model and predict labels for scientific abstracts.

    Args:
        model_dir: Path to saved model directory (contains model.pt, config.yaml, label_mapping.json).
        device: Device to run inference on. Auto-detects if None.
        thresholds_path: Path to optimized thresholds .npy file. If None, checks model_dir.
    """

    def __init__(
        self,
        model_dir: str,
        device: str | None = None,
        thresholds_path: str | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)

        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        # Load model
        self.model = SciBERTClassifier.load(str(self.model_dir), device=self.device)
        self.model.eval()

        # Load tokenizer
        backbone_name = self.model.config.model.backbone
        self.tokenizer = AutoTokenizer.from_pretrained(backbone_name)
        self.max_length = self.model.config.data.get("max_seq_length", 512)

        # Load label mapping
        label_mapping_path = self.model_dir / "label_mapping.json"
        if label_mapping_path.exists():
            with open(label_mapping_path, "r", encoding="utf-8") as f:
                mapping = json.load(f)
            self.label_names = mapping["label_names"]
            self.idx_to_label = {int(k): v for k, v in mapping["idx_to_label"].items()}
        else:
            self.label_names = DOMAIN_LABELS
            self.idx_to_label = {i: name for i, name in enumerate(DOMAIN_LABELS)}

        # Load thresholds
        self.thresholds: np.ndarray | None = None
        if thresholds_path:
            self.thresholds = np.load(thresholds_path)
        else:
            default_thresh = self.model_dir / "optimal_thresholds.npy"
            if default_thresh.exists():
                self.thresholds = np.load(str(default_thresh))

        logger.info(
            f"Predictor initialized: model={self.model_dir}, device={self.device}, "
            f"thresholds={'optimized' if self.thresholds is not None else 'default (0.5)'}"
        )

    def predict(self, text: str) -> dict[str, Any]:
        """Predict labels for a single abstract.

        Args:
            text: Scientific abstract text.

        Returns:
            Dict with keys:
                labels: List of predicted domain labels.
                probabilities: Dict of label name -> probability.
                embeddings: CLS token embedding as list of floats.
        """
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            # Get probabilities
            probs = self.model.predict_proba(input_ids, attention_mask)
            probs_np = probs.cpu().numpy()[0]

            # Get embeddings
            embeddings = self.model.get_embeddings(input_ids, attention_mask)
            embeddings_np = embeddings.cpu().numpy()[0]

        # Apply thresholds
        if self.thresholds is not None:
            predictions = (probs_np >= self.thresholds).astype(int)
        else:
            predictions = (probs_np >= 0.5).astype(int)

        # Build result
        predicted_labels = [
            self.label_names[i] for i in range(len(self.label_names)) if predictions[i]
        ]
        probabilities = {
            self.label_names[i]: float(probs_np[i]) for i in range(len(self.label_names))
        }

        return {
            "labels": predicted_labels,
            "probabilities": probabilities,
            "embeddings": embeddings_np.tolist(),
        }

    def predict_batch(
        self, texts: list[str], batch_size: int = 32
    ) -> list[dict[str, Any]]:
        """Predict labels for multiple abstracts.

        Args:
            texts: List of abstract texts.
            batch_size: Batch size for inference.

        Returns:
            List of prediction dicts (same format as predict()).
        """
        results: list[dict[str, Any]] = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]

            # Tokenize batch
            encoding = self.tokenizer(
                batch_texts,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)

            with torch.no_grad():
                probs = self.model.predict_proba(input_ids, attention_mask)
                probs_np = probs.cpu().numpy()
                embeddings = self.model.get_embeddings(input_ids, attention_mask)
                embeddings_np = embeddings.cpu().numpy()

            # Process each sample in the batch
            for j in range(len(batch_texts)):
                if self.thresholds is not None:
                    preds = (probs_np[j] >= self.thresholds).astype(int)
                else:
                    preds = (probs_np[j] >= 0.5).astype(int)

                predicted_labels = [
                    self.label_names[k]
                    for k in range(len(self.label_names))
                    if preds[k]
                ]
                probabilities = {
                    self.label_names[k]: float(probs_np[j, k])
                    for k in range(len(self.label_names))
                }

                results.append({
                    "labels": predicted_labels,
                    "probabilities": probabilities,
                    "embeddings": embeddings_np[j].tolist(),
                })

        return results
