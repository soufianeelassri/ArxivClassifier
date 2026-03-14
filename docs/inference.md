# Inference

## Overview

The inference system provides both a Python API and CLI commands for classifying scientific abstracts using a trained model.

## Python API

### Single Prediction

```python
from src.inference.predictor import Predictor

predictor = Predictor("outputs/checkpoints/best", device="cuda")

result = predictor.predict(
    "We propose a novel deep learning architecture for image classification "
    "that achieves state-of-the-art results on ImageNet."
)

print(result["labels"])          # ["Computer Science"]
print(result["probabilities"])   # {"Computer Science": 0.95, "Physics": 0.02, ...}
print(len(result["embeddings"])) # 768 (CLS token embedding)
```

### Batch Prediction

```python
texts = [
    "Quantum entanglement in multi-particle systems.",
    "Bayesian inference for parameter estimation.",
]

results = predictor.predict_batch(texts, batch_size=32)
for r in results:
    print(r["labels"], r["probabilities"])
```

### CSV Batch Prediction

```python
from src.inference.batch_predictor import BatchPredictor

batch = BatchPredictor(predictor)
df = batch.predict_csv(
    input_path="data/test_abstracts.csv",
    output_path="outputs/predictions/results.csv",
    text_column="abstract",
    batch_size=32,
)
```

The output CSV contains the original data plus:
- `predicted_labels`: Pipe-separated predicted domains
- `prob_{DomainName}`: Per-label probability columns

## CLI Commands

### Single Abstract

```bash
arxiv-classifier predict \
  --model-dir outputs/checkpoints/best \
  --text "We study convergence of gradient descent for non-convex optimization."
```

Output:
```
Predicted Labels: Computer Science, Mathematics, Statistics

Probabilities:
  Computer Science                0.8734 ████████████████████████████
  Mathematics                     0.8121 ████████████████████████
  Statistics                      0.7854 ███████████████████████
  Physics                         0.0523 █
  ...
```

### Batch from CSV

```bash
arxiv-classifier predict \
  --model-dir outputs/checkpoints/best \
  --input-csv data/test_abstracts.csv \
  --output-csv outputs/predictions/results.csv
```

## Threshold Handling

The predictor automatically loads optimized thresholds from `{model_dir}/optimal_thresholds.npy` if present. Otherwise, it uses a default threshold of 0.5 for all labels.

Custom thresholds can be provided:

```python
predictor = Predictor(
    "outputs/checkpoints/best",
    thresholds_path="path/to/custom_thresholds.npy"
)
```

## Device Selection

The predictor auto-detects the best available device (CUDA > MPS > CPU). Override with:

```python
predictor = Predictor("outputs/checkpoints/best", device="cpu")
```

## Prediction Result Format

Each prediction returns a dictionary:

```python
{
    "labels": ["Computer Science", "Statistics"],  # predicted domains
    "probabilities": {                              # per-label sigmoid outputs
        "Biology": 0.02,
        "Computer Science": 0.87,
        "Economics": 0.01,
        "Electrical Engineering": 0.03,
        "Mathematics": 0.45,
        "Physics": 0.05,
        "Quantitative Finance": 0.01,
        "Statistics": 0.78,
    },
    "embeddings": [0.123, -0.456, ...]  # 768-dim CLS embedding
}
```
