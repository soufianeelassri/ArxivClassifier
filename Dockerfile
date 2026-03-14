FROM python:3.11-slim AS base

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -r appuser && useradd -r -g appuser -m -d /home/appuser appuser

WORKDIR /app

# Install Python dependencies first (caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY pyproject.toml .
COPY src/ src/
COPY scripts/ scripts/
COPY configs/ configs/
COPY Makefile .

# Install project in editable mode
RUN pip install --no-cache-dir -e .

# Create data and output directories
RUN mkdir -p data/raw data/interim data/processed \
    outputs/checkpoints outputs/figures outputs/logs outputs/predictions \
    && chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Default: show help
ENTRYPOINT ["arxiv-classifier"]
CMD ["--help"]
