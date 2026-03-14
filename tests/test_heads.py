"""Tests for src.models.heads — all classifier head types."""

from __future__ import annotations

import pytest
import torch

from src.models.heads import (
    HEAD_REGISTRY,
    AttentionPoolHead,
    BiLSTMHead,
    ClassifierHead,
    MeanPoolHead,
    PooledHead,
    create_head,
)


# Test dimensions
BATCH_SIZE = 4
SEQ_LEN = 32
HIDDEN_DIM = 128
NUM_LABELS = 8
DROPOUT = 0.0  # Disable dropout for deterministic tests


@pytest.fixture
def hidden_states() -> torch.Tensor:
    """Fake transformer hidden states."""
    torch.manual_seed(42)
    return torch.randn(BATCH_SIZE, SEQ_LEN, HIDDEN_DIM)


@pytest.fixture
def attention_mask() -> torch.Tensor:
    """Attention mask with some padding."""
    mask = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
    # Add some padding to last sample
    mask[-1, 20:] = 0
    return mask


# ─── PooledHead ───────────────────────────────────────────────────────────────


class TestPooledHead:
    def test_output_shape(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> None:
        head = PooledHead(HIDDEN_DIM, NUM_LABELS, DROPOUT)
        logits = head(hidden_states, attention_mask)
        assert logits.shape == (BATCH_SIZE, NUM_LABELS)

    def test_output_dtype(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> None:
        head = PooledHead(HIDDEN_DIM, NUM_LABELS, DROPOUT)
        logits = head(hidden_states, attention_mask)
        assert logits.dtype == torch.float32

    def test_gradient_flow(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> None:
        head = PooledHead(HIDDEN_DIM, NUM_LABELS, DROPOUT)
        hs = hidden_states.requires_grad_(True)
        logits = head(hs, attention_mask)
        loss = logits.sum()
        loss.backward()
        assert hs.grad is not None


# ─── MeanPoolHead ─────────────────────────────────────────────────────────────


class TestMeanPoolHead:
    def test_output_shape(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> None:
        head = MeanPoolHead(HIDDEN_DIM, NUM_LABELS, DROPOUT)
        logits = head(hidden_states, attention_mask)
        assert logits.shape == (BATCH_SIZE, NUM_LABELS)

    def test_masking_matters(self, hidden_states: torch.Tensor) -> None:
        """Different masks should produce different outputs."""
        head = MeanPoolHead(HIDDEN_DIM, NUM_LABELS, DROPOUT)
        head.eval()

        mask_full = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
        mask_half = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
        mask_half[:, SEQ_LEN // 2:] = 0

        out_full = head(hidden_states, mask_full)
        out_half = head(hidden_states, mask_half)
        assert not torch.allclose(out_full, out_half)


# ─── AttentionPoolHead ────────────────────────────────────────────────────────


class TestAttentionPoolHead:
    def test_output_shape(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> None:
        head = AttentionPoolHead(HIDDEN_DIM, NUM_LABELS, DROPOUT)
        logits = head(hidden_states, attention_mask)
        assert logits.shape == (BATCH_SIZE, NUM_LABELS)

    def test_masking_zeroes_padding(self, hidden_states: torch.Tensor) -> None:
        """Padding tokens should not contribute to output."""
        head = AttentionPoolHead(HIDDEN_DIM, NUM_LABELS, DROPOUT)
        head.eval()

        # All attended
        mask_full = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
        # Partial padding
        mask_partial = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
        mask_partial[:, SEQ_LEN // 2:] = 0

        out1 = head(hidden_states, mask_full)
        out2 = head(hidden_states, mask_partial)
        assert not torch.allclose(out1, out2)


# ─── BiLSTMHead ───────────────────────────────────────────────────────────────


class TestBiLSTMHead:
    def test_output_shape(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> None:
        head = BiLSTMHead(HIDDEN_DIM, NUM_LABELS, DROPOUT, lstm_hidden=64, lstm_layers=1)
        logits = head(hidden_states, attention_mask)
        assert logits.shape == (BATCH_SIZE, NUM_LABELS)

    def test_multi_layer(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> None:
        head = BiLSTMHead(HIDDEN_DIM, NUM_LABELS, DROPOUT, lstm_hidden=64, lstm_layers=2)
        logits = head(hidden_states, attention_mask)
        assert logits.shape == (BATCH_SIZE, NUM_LABELS)

    def test_gradient_flow(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> None:
        head = BiLSTMHead(HIDDEN_DIM, NUM_LABELS, DROPOUT, lstm_hidden=64, lstm_layers=1)
        hs = hidden_states.requires_grad_(True)
        logits = head(hs, attention_mask)
        loss = logits.sum()
        loss.backward()
        assert hs.grad is not None


# ─── Head Registry & Factory ─────────────────────────────────────────────────


class TestHeadRegistry:
    def test_registry_contains_all_heads(self) -> None:
        expected = {"pooled", "meanpool", "attention", "bilstm"}
        assert set(HEAD_REGISTRY.keys()) == expected

    def test_create_head_pooled(self) -> None:
        head = create_head("pooled", HIDDEN_DIM, NUM_LABELS)
        assert isinstance(head, PooledHead)

    def test_create_head_meanpool(self) -> None:
        head = create_head("meanpool", HIDDEN_DIM, NUM_LABELS)
        assert isinstance(head, MeanPoolHead)

    def test_create_head_attention(self) -> None:
        head = create_head("attention", HIDDEN_DIM, NUM_LABELS)
        assert isinstance(head, AttentionPoolHead)

    def test_create_head_bilstm(self) -> None:
        head = create_head("bilstm", HIDDEN_DIM, NUM_LABELS, lstm_hidden=64)
        assert isinstance(head, BiLSTMHead)

    def test_create_head_invalid_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown head type"):
            create_head("invalid", HIDDEN_DIM, NUM_LABELS)

    @pytest.mark.parametrize("head_type", ["pooled", "meanpool", "attention", "bilstm"])
    def test_all_heads_produce_correct_shape(
        self, head_type: str, hidden_states: torch.Tensor, attention_mask: torch.Tensor
    ) -> None:
        kwargs = {}
        if head_type == "bilstm":
            kwargs = {"lstm_hidden": 64, "lstm_layers": 1}
        head = create_head(head_type, HIDDEN_DIM, NUM_LABELS, DROPOUT, **kwargs)
        logits = head(hidden_states, attention_mask)
        assert logits.shape == (BATCH_SIZE, NUM_LABELS)

    @pytest.mark.parametrize("head_type", ["pooled", "meanpool", "attention", "bilstm"])
    def test_all_heads_are_nn_modules(self, head_type: str) -> None:
        kwargs = {}
        if head_type == "bilstm":
            kwargs = {"lstm_hidden": 64, "lstm_layers": 1}
        head = create_head(head_type, HIDDEN_DIM, NUM_LABELS, **kwargs)
        assert isinstance(head, torch.nn.Module)
        assert isinstance(head, ClassifierHead)
