# Dataset

## Source

The project uses the [arXiv Dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv) hosted on Kaggle. This dataset contains metadata for over 2 million scientific papers, including titles, abstracts, and category labels.

**File**: `arxiv-metadata-oai-snapshot.json` (~4 GB, newline-delimited JSON)

## Acquisition

### Kaggle API

```bash
# Set credentials
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_api_key

# Download via CLI
arxiv-classifier preprocess --config configs/default.yaml

# Or manually
python scripts/download_dataset.py
```

The download script (`scripts/download_dataset.py`) uses the Kaggle API to download and extract the dataset to `data/raw/`.

## Label Taxonomy

Raw arXiv categories are mapped to 8 coarse scientific domains:

| arXiv Prefix | Domain |
|---|---|
| `cs.*` | Computer Science |
| `math.*` | Mathematics |
| `stat.*` | Statistics |
| `q-bio.*` | Biology |
| `q-fin.*` | Quantitative Finance |
| `econ.*` | Economics |
| `eess.*` | Electrical Engineering |
| `hep-*`, `cond-mat`, `gr-qc`, `quant-ph`, `astro-ph`, `nucl-*`, `nlin`, `physics`, `math-ph` | Physics |

This mapping is defined in `src/data/preprocessing.py` as `ARXIV_COARSE_MAP` and `PHYSICS_CATEGORIES`.

## Preprocessing Pipeline

The pipeline is implemented in `scripts/build_dataset.py` and `src/data/preprocessing.py`.

### Steps

1. **Stream JSON**: Parse the large JSON file line-by-line without loading into memory (`stream_arxiv_json`).
2. **Filter**: Remove papers with short/empty abstracts, withdrawn papers, unmappable categories, and duplicates (`filter_valid_papers`).
3. **Clean text**: Normalize unicode, strip LaTeX commands, remove `$` delimiters, collapse whitespace (`clean_abstract`).
4. **Map categories**: Convert fine-grained arXiv categories to coarse domain labels (`map_categories`).
5. **Sample**: Select ~15,000 papers preserving label distribution with minimum representation per domain (`stratified_multilabel_sample`).
6. **Split**: Stratified train/val/test split at 70/15/15 (`create_splits`).

### Sampling Strategy

Target: **15,000 samples** (min 12,000, max 20,000).

The sampling algorithm ensures:
- Minimum 200 samples per label (configurable via `min_per_label`)
- Proportional distribution across domains
- Multi-label samples preserved
- Deterministic via seed control

### Output Files

All saved to `data/processed/`:

| File | Description |
|---|---|
| `processed_dataset.csv` | Full sampled dataset before splitting |
| `train_split.csv` | Training set (~10,500 samples) |
| `val_split.csv` | Validation set (~2,250 samples) |
| `test_split.csv` | Test set (~2,250 samples) |
| `label_mapping.json` | Label-to-index and index-to-label mappings |

### CSV Schema

| Column | Type | Description |
|---|---|---|
| `id` | string | arXiv paper ID |
| `title` | string | Paper title |
| `abstract` | string | Cleaned abstract text |
| `categories` | string | Raw arXiv categories |
| `labels` | string | Pipe-separated domain labels (e.g., `Computer Science\|Statistics`) |

## Tokenization

Abstracts are tokenized on-the-fly in `ArXivDataset.__getitem__()` using the SciBERT tokenizer:

- Model: `allenai/scibert_scivocab_uncased`
- Max length: 512 tokens (configurable)
- Padding: `max_length`
- Truncation: enabled

Labels are encoded as binary vectors using `LabelEncoder` (wraps sklearn's `MultiLabelBinarizer`).
