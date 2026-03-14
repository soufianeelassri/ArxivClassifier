.PHONY: install install-dev preprocess train evaluate predict visualize experiment test test-fast lint clean docker-build docker-train help

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]" -r requirements-dev.txt

preprocess:
	arxiv-classifier preprocess --config configs/default.yaml

train:
	arxiv-classifier train --config configs/default.yaml

evaluate:
	arxiv-classifier evaluate --model-dir outputs/checkpoints/best --split test

predict:
	arxiv-classifier predict --model-dir outputs/checkpoints/best --text "$(TEXT)"

visualize:
	arxiv-classifier visualize --model-dir outputs/checkpoints/best

experiment:
	arxiv-classifier run-experiment --config configs/default.yaml

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

test-fast:
	pytest tests/ -v -x -k "not slow"

lint:
	ruff check src/ tests/
	mypy src/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf build/ dist/ *.egg-info/

docker-build:
	docker compose build

docker-train:
	docker compose run train

docker-test:
	docker compose run test

help:
	@echo "Available targets:"
	@echo "  install       Install project in editable mode"
	@echo "  install-dev   Install with dev dependencies"
	@echo "  preprocess    Download and preprocess arXiv dataset"
	@echo "  train         Train the SciBERT classifier"
	@echo "  evaluate      Evaluate trained model on test set"
	@echo "  predict       Predict labels (set TEXT='abstract...')"
	@echo "  visualize     Generate training and analysis plots"
	@echo "  experiment    Run full pipeline end-to-end"
	@echo "  test          Run all tests with coverage"
	@echo "  test-fast     Run fast tests only (skip model downloads)"
	@echo "  lint          Run ruff and mypy"
	@echo "  clean         Remove build artifacts and caches"
	@echo "  docker-build  Build Docker image"
	@echo "  docker-train  Run training in Docker"
	@echo "  docker-test   Run tests in Docker"
