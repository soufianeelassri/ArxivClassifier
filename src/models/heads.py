"""Classification heads: Pooled, MeanPool, Attention, BiLSTM.

All heads share a common interface:
    forward(hidden_states, attention_mask) -> logits

Where:
    hidden_states: (batch, seq_len, hidden_dim) from transformer backbone
    attention_mask: (batch, seq_len) binary mask
    logits: (batch, num_labels) raw logits (pre-sigmoid)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ClassifierHead(nn.Module):
    """Abstract base class for all classifier heads."""

    def __init__(self, hidden_dim: int, num_labels: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_labels = num_labels
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        raise NotImplementedError


class PooledHead(ClassifierHead):
    """CLS token pooling: takes the [CLS] token embedding and projects to labels.

    Architecture: hidden_states[:, 0, :] -> dropout -> linear -> logits
    """

    def __init__(self, hidden_dim: int, num_labels: int, dropout: float = 0.1) -> None:
        super().__init__(hidden_dim, num_labels, dropout)
        self.dense = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.Tanh()
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        # Take CLS token (first token)
        cls_output = hidden_states[:, 0, :]
        pooled = self.dense(cls_output)
        pooled = self.activation(pooled)
        pooled = self.dropout(pooled)
        return self.classifier(pooled)


class MeanPoolHead(ClassifierHead):
    """Mean pooling: averages all token embeddings (masked) and projects to labels.

    Architecture: masked_mean(hidden_states) -> dropout -> linear -> logits
    """

    def __init__(self, hidden_dim: int, num_labels: int, dropout: float = 0.1) -> None:
        super().__init__(hidden_dim, num_labels, dropout)
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        # Expand mask to match hidden_states dimensions
        mask_expanded = attention_mask.unsqueeze(-1).expand_as(hidden_states).float()

        # Sum masked embeddings and divide by mask count
        sum_embeddings = (hidden_states * mask_expanded).sum(dim=1)
        mask_sum = mask_expanded.sum(dim=1).clamp(min=1e-9)
        mean_pooled = sum_embeddings / mask_sum

        mean_pooled = self.dropout(mean_pooled)
        return self.classifier(mean_pooled)


class AttentionPoolHead(ClassifierHead):
    """Attention pooling: learns attention weights over tokens for weighted sum.

    Architecture:
        scores = linear(hidden_states) -> masked softmax
        weighted_sum = sum(scores * hidden_states)
        -> dropout -> linear -> logits
    """

    def __init__(self, hidden_dim: int, num_labels: int, dropout: float = 0.1) -> None:
        super().__init__(hidden_dim, num_labels, dropout)
        self.attention = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        # Compute attention scores: (batch, seq_len, 1)
        scores = self.attention(hidden_states)

        # Mask padding tokens with large negative value
        mask = attention_mask.unsqueeze(-1).float()
        scores = scores.masked_fill(mask == 0, float("-inf"))

        # Softmax over sequence dimension
        weights = torch.softmax(scores, dim=1)

        # Weighted sum: (batch, hidden_dim)
        weighted = (hidden_states * weights).sum(dim=1)

        weighted = self.dropout(weighted)
        return self.classifier(weighted)


class BiLSTMHead(ClassifierHead):
    """BiLSTM head: runs a bidirectional LSTM over token embeddings.

    Architecture:
        hidden_states -> BiLSTM -> concat(forward_last, backward_last)
        -> dropout -> linear -> logits
    """

    def __init__(
        self,
        hidden_dim: int,
        num_labels: int,
        dropout: float = 0.1,
        lstm_hidden: int = 256,
        lstm_layers: int = 1,
    ) -> None:
        super().__init__(hidden_dim, num_labels, dropout)
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(lstm_hidden * 2, num_labels)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        # Get actual sequence lengths from attention mask
        lengths = attention_mask.sum(dim=1).cpu()

        # Pack padded sequences for efficient LSTM processing
        packed = nn.utils.rnn.pack_padded_sequence(
            hidden_states, lengths, batch_first=True, enforce_sorted=False
        )

        # Run BiLSTM
        packed_output, (h_n, _) = self.lstm(packed)

        # h_n shape: (num_layers * 2, batch, lstm_hidden)
        # Concatenate final forward and backward hidden states
        forward_final = h_n[-2]  # (batch, lstm_hidden)
        backward_final = h_n[-1]  # (batch, lstm_hidden)
        concat = torch.cat([forward_final, backward_final], dim=-1)

        concat = self.dropout(concat)
        return self.classifier(concat)


# ─── Registry ────────────────────────────────────────────────────────────────

HEAD_REGISTRY: dict[str, type[ClassifierHead]] = {
    "pooled": PooledHead,
    "meanpool": MeanPoolHead,
    "attention": AttentionPoolHead,
    "bilstm": BiLSTMHead,
}


def create_head(
    head_type: str,
    hidden_dim: int,
    num_labels: int,
    dropout: float = 0.1,
    **kwargs: int,
) -> ClassifierHead:
    """Create a classifier head by name.

    Args:
        head_type: One of "pooled", "meanpool", "attention", "bilstm".
        hidden_dim: Transformer hidden dimension.
        num_labels: Number of output labels.
        dropout: Dropout rate.
        **kwargs: Additional args (e.g. lstm_hidden, lstm_layers for BiLSTM).

    Returns:
        Instantiated classifier head.

    Raises:
        ValueError: If head_type is not recognized.
    """
    if head_type not in HEAD_REGISTRY:
        raise ValueError(
            f"Unknown head type '{head_type}'. "
            f"Available: {list(HEAD_REGISTRY.keys())}"
        )

    head_cls = HEAD_REGISTRY[head_type]

    if head_type == "bilstm":
        return head_cls(
            hidden_dim=hidden_dim,
            num_labels=num_labels,
            dropout=dropout,
            lstm_hidden=kwargs.get("lstm_hidden", 256),
            lstm_layers=kwargs.get("lstm_layers", 1),
        )

    return head_cls(hidden_dim=hidden_dim, num_labels=num_labels, dropout=dropout)
