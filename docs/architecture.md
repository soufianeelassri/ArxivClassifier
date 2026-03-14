# Architecture

## Overview

The SciBERT Multi-Label Classifier uses a two-stage architecture:

1. **Backbone**: A pretrained SciBERT transformer encodes input tokens into contextual embeddings.
2. **Classifier Head**: One of four interchangeable heads projects embeddings to label logits.

## Model Class: `SciBERTClassifier`

Located in `src/models/classifier.py`. This is the main model class.

```python
from src.models.classifier import SciBERTClassifier

model = SciBERTClassifier(config)
```

### Key Methods

| Method | Description |
|---|---|
| `forward(input_ids, attention_mask, labels=None)` | Full forward pass. Returns `{"logits", "loss"}`. |
| `predict_proba(input_ids, attention_mask)` | Sigmoid-activated probabilities in [0, 1]. |
| `predict_labels(input_ids, attention_mask, thresholds=None)` | Binary predictions using thresholds (default 0.5). |
| `get_embeddings(input_ids, attention_mask)` | CLS token embeddings for visualization. |
| `freeze_backbone()` / `unfreeze_backbone()` | Toggle backbone gradient computation. |
| `save(path, label_mapping=None)` | Save model.pt + config.yaml + label_mapping.json. |
| `SciBERTClassifier.load(path, device)` | Class method to reload a saved model. |

## Classifier Heads

All heads are defined in `src/models/heads.py` and share the `ClassifierHead` base class.

### Interface

```python
forward(hidden_states: Tensor, attention_mask: Tensor) -> Tensor
# hidden_states: (batch, seq_len, hidden_dim)
# attention_mask: (batch, seq_len)
# returns: logits (batch, num_labels)
```

### PooledHead

Uses the [CLS] token embedding (first token), passes through a dense layer with tanh activation, then projects to num_labels.

```
[CLS] embedding → Linear(768, 768) → Tanh → Dropout → Linear(768, 8)
```

### MeanPoolHead

Computes masked mean pooling across all tokens, then projects to labels.

```
mean(hidden_states * mask) → Dropout → Linear(768, 8)
```

### AttentionPoolHead

Learns a single-head attention layer that computes weights over tokens, then takes a weighted sum.

```
scores = Linear(768, 1)  →  masked softmax  →  weighted_sum(hidden_states)  →  Dropout → Linear(768, 8)
```

### BiLSTMHead

Runs a bidirectional LSTM over token embeddings and concatenates final forward and backward hidden states.

```
hidden_states → BiLSTM(768, lstm_hidden) → concat(h_forward[-1], h_backward[-1]) → Dropout → Linear(lstm_hidden*2, 8)
```

## Head Registry

Heads are registered in `HEAD_REGISTRY` and created via the `create_head()` factory function:

```python
from src.models.heads import create_head

head = create_head("attention", hidden_dim=768, num_labels=8, dropout=0.1)
```

## Loss Function

`BCEWithLogitsLoss` is used for multi-label classification. It combines sigmoid activation with binary cross-entropy for numerical stability. Each label is treated as an independent binary classification task.

## Multi-Label Output

The model outputs raw logits (pre-sigmoid). For inference:
- Apply `torch.sigmoid()` for probabilities
- Apply per-label thresholds (optimized or default 0.5) for binary predictions
