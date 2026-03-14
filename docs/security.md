# Security Practices

## Credential Handling

### Environment Variables

Sensitive credentials (Kaggle API keys, W&B tokens) are managed through environment variables and `.env` files. **Never commit credentials to version control.**

```bash
# Copy the example and fill in your values
cp .env.example .env
```

The `.env` file is listed in `.gitignore` and will not be tracked by git.

### Supported Variables

| Variable | Purpose | Required |
|---|---|---|
| `KAGGLE_USERNAME` | Kaggle API authentication | For dataset download |
| `KAGGLE_KEY` | Kaggle API key | For dataset download |
| `WANDB_API_KEY` | Weights & Biases logging | Optional |

## File I/O Safety

All file operations in `src/utils/io.py` follow safe practices:

- **Parent directory creation**: `mkdir(parents=True, exist_ok=True)` before writes
- **Explicit encoding**: All file operations use `encoding="utf-8"`
- **Path validation**: Paths are resolved via `pathlib.Path` to prevent traversal

## Dependency Security

- All dependencies are **pinned to minimum versions** in `requirements.txt`
- No dependencies are loaded from private or untrusted registries
- The project uses only well-established, actively maintained libraries

## Data Security

- Raw dataset files are excluded from git via `.gitignore` (`data/raw/`, `data/processed/`)
- Model checkpoints and outputs are excluded (`outputs/`, `*.pt`, `*.bin`)
- No personally identifiable information (PII) is stored; arXiv metadata is publicly available

## Docker Security

- The Dockerfile uses a non-root user (`appuser`) for running the application
- Only necessary files are copied into the image
- `.dockerignore` prevents sensitive files from being included in the build context

## Config System

The OmegaConf config system supports environment variable overrides with the `ARXIV_` prefix. This allows runtime configuration without modifying files:

```bash
export ARXIV_TRAINING__EPOCHS=5
```

Double underscores (`__`) map to nested config keys (e.g., `training.epochs`).

## Reporting Vulnerabilities

If you discover a security vulnerability, please open an issue on the repository with the `security` label.
