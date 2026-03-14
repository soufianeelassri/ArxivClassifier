# SciBERT Multi-Label Scientific Article Classification

A production-grade system for classifying scientific article abstracts into multiple scientific domains using a fine-tuned [SciBERT](https://github.com/allenai/scibert) backbone.

## Overview

This project fine-tunes **SciBERT** (`allenai/scibert_scivocab_uncased`) for multi-label classification of arXiv paper abstracts into 8 coarse scientific domains:

| Domain | arXiv Prefix |
|---|---|
| Biology | `q-bio.*` |
| Computer Science | `cs.*` |
| Economics | `econ.*` |
| Electrical Engineering | `eess.*` |
| Mathematics | `math.*` |
| Physics | `hep-*`, `cond-mat`, `quant-ph`, ... |
| Quantitative Finance | `q-fin.*` |
| Statistics | `stat.*` |

Each article can belong to **multiple domains** simultaneously.

## Features

- **4 interchangeable classifier heads**: Pooled (CLS), Mean Pooling, Attention Pooling, BiLSTM
- **Hardware-aware training**: Auto-detects GPU/CPU and adapts batch size, precision, and sequence length
- **Per-label threshold optimization**: Grid search on validation set for optimal F1 per class
- **Error analysis**: Identifies false positives, false negatives, confused label pairs, and uncertain predictions
- **Visualization**: Training curves, label distributions, co-occurrence heatmaps, t-SNE/UMAP embeddings
- **CLI interface**: Full pipeline accessible via `arxiv-classifier` commands
- **Reproducibility**: Seed control, config snapshots, experiment versioning

## Quick Start

### 1. Installation

```bash
# Clone and install
git clone https://github.com/your-username/scibert-multilabel-classifier.git
cd scibert-multilabel-classifier

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install
pip install -e .
# Or with all dependencies (including dev/testing)
pip install -r requirements.txt
```

### 2. Dataset Download

The project uses the [arXiv Dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv) from Kaggle (~4 GB).

```bash
# Set Kaggle credentials
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_api_key

# Or copy .env.example to .env and fill in credentials
cp .env.example .env
```

### 3. Run Full Pipeline

```bash
# One command to preprocess, train, evaluate, and visualize
arxiv-classifier run-experiment --config configs/default.yaml

# Or step by step:
arxiv-classifier preprocess
arxiv-classifier train
arxiv-classifier evaluate --model-dir outputs/checkpoints/best
arxiv-classifier visualize --model-dir outputs/checkpoints/best
```

### 4. Predict

```bash
# Single abstract
arxiv-classifier predict \
  --model-dir outputs/checkpoints/best \
  --text "We propose a novel neural network architecture for image segmentation."

# Batch prediction from CSV
arxiv-classifier predict \
  --model-dir outputs/checkpoints/best \
  --input-csv data/test_abstracts.csv \
  --output-csv outputs/results.csv
```

## Project Structure

```
ArxivClassifier/
├── configs/
│   ├── default.yaml              # Base configuration
│   ├── train.yaml                # Training overrides
│   └── experiment/               # Head-specific experiments
│       ├── pooled_head.yaml
│       ├── meanpool_head.yaml
│       ├── attention_head.yaml
│       ├── bilstm_head.yaml
│       └── example_full.yaml
├── data/
│   ├── raw/                      # Raw arXiv metadata
│   └── processed/                # Final train/val/test CSVs
├── docs/
│   ├── architecture.md
│   ├── dataset.md
│   ├── training.md
│   ├── inference.md
│   └── security.md
├── scripts/
│   ├── download_dataset.py       # Kaggle download
│   ├── build_dataset.py          # Filter, sample, split
│   └── preprocess_data.py        # Text cleaning
├── src/
│   ├── cli.py                    # Click CLI
│   ├── settings.py               # Config management
│   ├── data/                     # Dataset, DataModule, label encoding
│   ├── models/                   # SciBERT classifier + heads
│   ├── training/                 # Trainer, callbacks, optimizer, hardware
│   ├── evaluation/               # Metrics, thresholds, error analysis
│   ├── inference/                # Predictor, batch predictor
│   ├── visualization/            # Plots (training, labels, embeddings)
│   └── utils/                    # I/O, logging, reproducibility
├── tests/                        # Pytest test suite
├── outputs/
│   ├── checkpoints/              # Model checkpoints
│   ├── figures/                  # Generated plots
│   └── logs/                     # Training logs
├── .env.example                  # Environment variables template
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Configuration

All settings are managed via YAML configs with [OmegaConf](https://omegaconf.readthedocs.io/).

```bash
# Override any config value from CLI
arxiv-classifier train -o training.epochs=5 -o model.head_type=attention

# Or set via environment variables (ARXIV_ prefix)
export ARXIV_TRAINING__EPOCHS=5
```

Key configuration options in `configs/default.yaml`:

| Section | Key | Default | Description |
|---|---|---|---|
| `model.head_type` | pooled | Classifier head: `pooled`, `meanpool`, `attention`, `bilstm` |
| `model.backbone` | allenai/scibert_scivocab_uncased | HuggingFace model name |
| `training.epochs` | 10 | Maximum training epochs |
| `training.batch_size` | 16 | Batch size (auto-adjusted by hardware profiler) |
| `training.learning_rate` | 2e-5 | Peak learning rate |
| `training.mixed_precision` | true | FP16/AMP training |
| `data.sample_size` | 15000 | Target dataset size |
| `data.max_seq_length` | 512 | Max tokenized sequence length |

## Hardware Scaling

The system automatically detects your hardware and adapts training parameters:

| Tier | GPU VRAM | Batch Size | Grad Accum | Seq Length | Mixed Precision |
|---|---|---|---|---|---|
| High | >= 16 GB | 32 | 1 | 512 | Yes |
| Medium | 6-16 GB | 16 | 1 | 512 | Yes |
| Low (GPU) | < 6 GB | 8 | 2 | 256 | Yes |
| CPU only | N/A | 4 | 4 | 256 | No |

Hardware profile is saved to `outputs/system_profile.json` for reproducibility.

## Model Architecture

```
Input Abstract
    │
    ▼
SciBERT Backbone (allenai/scibert_scivocab_uncased)
    │
    ▼  hidden_states: (batch, seq_len, 768)
    │
    ▼
Classifier Head (one of four)
    │
    ▼  logits: (batch, 8)
    │
    ▼
BCEWithLogitsLoss + Sigmoid → Multi-label predictions
```

### Classifier Heads

| Head | Method | Best For |
|---|---|---|
| **PooledHead** | [CLS] token → Dense → Tanh → Linear | Fast baseline |
| **MeanPoolHead** | Masked mean of all tokens → Linear | Balanced attention |
| **AttentionPoolHead** | Learned attention weights → Weighted sum → Linear | Adaptive focus |
| **BiLSTMHead** | BiLSTM over tokens → Concat final states → Linear | Sequential context |

## Evaluation

Metrics computed after training:
- Micro/Macro/Weighted F1
- Precision, Recall
- Subset accuracy (exact match)
- Hamming loss
- Per-label F1, Precision, Recall

Threshold optimization finds per-label optimal thresholds via grid search on the validation set.

## Testing

```bash
# Run all tests
make test

# Run fast tests only (no model downloads)
make test-fast

# With pytest directly
pytest tests/ -v -m "not slow"
```

## Docker

```bash
# Build
docker compose build

# Run training
docker compose run train

# Or use make
make docker-build
make docker-train
```

## Development

```bash
# Install dev dependencies
make install-dev

# Lint
make lint

# Clean build artifacts
make clean
```

## Documentation

See the `docs/` directory for detailed documentation:

- [Architecture](docs/architecture.md) — Model design and head implementations
- [Dataset](docs/dataset.md) — Data acquisition, preprocessing, and sampling
- [Training](docs/training.md) — Training pipeline, callbacks, and hardware adaptation
- [Inference](docs/inference.md) — Prediction API and CLI usage
- [Security](docs/security.md) — Security practices and credential handling

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
