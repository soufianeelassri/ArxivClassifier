"""CLI interface for the ArXiv Classifier.

Commands: preprocess, train, evaluate, predict, visualize, run-experiment.
"""

from __future__ import annotations

from pathlib import Path

import click
import numpy as np
import torch
from omegaconf import OmegaConf

from scripts.build_dataset import build_dataset
from scripts.download_dataset import download_arxiv_dataset
from src.data.datamodule import ArXivDataModule
from src.evaluation.error_analysis import ErrorAnalyzer
from src.evaluation.metrics import MetricsCalculator
from src.evaluation.threshold import ThresholdOptimizer
from src.inference.batch_predictor import BatchPredictor
from src.inference.predictor import Predictor
from src.models.classifier import SciBERTClassifier
from src.models.model_factory import create_model
from src.settings import load_config
from src.training.callbacks import EarlyStopping, ModelCheckpoint, WandbCallback
from src.training.hardware import HardwareProfiler
from src.training.trainer import Trainer
from src.utils.io import load_json, save_json
from src.utils.logging import setup_logging
from src.utils.reproducibility import seed_everything
from src.visualization.embedding_plots import plot_tsne_embeddings, plot_umap_embeddings
from src.visualization.label_plots import (
    plot_label_cooccurrence,
    plot_label_distribution,
    plot_per_label_metrics,
)
from src.visualization.training_plots import plot_training_curves


@click.group()
@click.version_option(version="1.0.0", prog_name="arxiv-classifier")
def cli() -> None:
    """SciBERT Multi-Label Scientific Article Classification."""
    pass


@cli.command()
@click.option("--config", default="configs/default.yaml", help="Path to config file.")
@click.option("--skip-download", is_flag=True, help="Skip Kaggle download step.")
def preprocess(config: str, skip_download: bool) -> None:
    """Download, filter, sample, and split the arXiv dataset."""
    cfg = load_config(config)
    setup_logging(cfg.logging.level, cfg.logging.log_file)

    if not skip_download:
        raw_dir = str(Path(cfg.data.raw_path).parent)
        download_arxiv_dataset(raw_dir)

    build_dataset(config)


@cli.command()
@click.option("--config", default="configs/default.yaml", help="Path to config file.")
@click.option("--override", "-o", multiple=True, help="Dot-notation config overrides.")
def train(config: str, override: tuple[str, ...]) -> None:
    """Train the SciBERT classifier."""
    cfg = load_config(config, list(override) if override else None)
    setup_logging(cfg.logging.level, cfg.logging.log_file)
    seed_everything(cfg.data.seed)

    # Detect hardware and adapt config
    hw_profile = HardwareProfiler.detect()
    cfg = HardwareProfiler.apply_profile(cfg, hw_profile)
    HardwareProfiler.save_profile(hw_profile)

    # Setup data
    datamodule = ArXivDataModule(cfg)
    datamodule.setup()

    # Create model
    model = create_model(cfg)

    # Build callbacks
    callbacks = [
        EarlyStopping(
            patience=cfg.training.early_stopping_patience,
            metric=cfg.training.early_stopping_metric,
        ),
        ModelCheckpoint(
            save_dir=cfg.training.checkpoint_dir,
            metric=cfg.training.early_stopping_metric,
        ),
    ]
    if cfg.training.use_wandb:
        callbacks.append(
            WandbCallback(
                project=cfg.training.wandb_project,
                run_name=cfg.training.get("wandb_run_name"),
                config=OmegaConf.to_container(cfg, resolve=True),
            )
        )

    # Train
    trainer = Trainer(model, cfg, datamodule, hw_profile, callbacks)
    trainer.fit()

    click.echo("Training complete!")


@cli.command()
@click.option("--model-dir", required=True, help="Path to saved model directory.")
@click.option("--split", default="test", type=click.Choice(["val", "test"]))
@click.option("--config", default="configs/default.yaml", help="Path to config file.")
def evaluate(model_dir: str, split: str, config: str) -> None:
    """Evaluate a trained model on val or test split."""
    cfg = load_config(config)
    setup_logging(cfg.logging.level, cfg.logging.log_file)

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SciBERTClassifier.load(model_dir, device=device)

    # Setup data
    datamodule = ArXivDataModule(cfg)
    datamodule.setup()

    # Get dataloader for the requested split
    if split == "val":
        dataloader = datamodule.val_dataloader()
    else:
        dataloader = datamodule.test_dataloader()

    # Collect predictions
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            probs = model.predict_proba(input_ids, attention_mask)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(batch["labels"].numpy())

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)

    # Threshold optimization on val set
    if cfg.evaluation.threshold_optimization:
        click.echo("Optimizing thresholds on validation set...")
        val_probs, val_labels = [], []
        with torch.no_grad():
            for batch in datamodule.val_dataloader():
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                probs = model.predict_proba(input_ids, attention_mask)
                val_probs.append(probs.cpu().numpy())
                val_labels.append(batch["labels"].numpy())

        optimizer = ThresholdOptimizer(num_labels=cfg.model.num_labels)
        thresholds = optimizer.optimize(
            np.concatenate(val_labels), np.concatenate(val_probs)
        )
        y_pred = optimizer.apply(y_prob, thresholds)

        # Save thresholds
        out_dir = Path(model_dir)
        optimizer.save(str(out_dir / "optimal_thresholds.npy"))
    else:
        y_pred = (y_prob >= 0.5).astype(int)

    # Compute metrics
    label_mapping = {i: name for i, name in enumerate(datamodule.label_names)}
    calc = MetricsCalculator(label_mapping)
    result = calc.compute_all(y_true, y_pred, y_prob)
    click.echo(calc.format_report(result))

    # Save metrics
    save_json(calc.to_dict(result), f"outputs/metrics_{split}.json")

    # Error analysis
    analyzer = ErrorAnalyzer(label_mapping)
    split_df = datamodule.get_split_df(split)
    report = analyzer.analyze(
        split_df["abstract"].tolist(), y_true, y_pred, y_prob,
        top_k=cfg.evaluation.error_analysis_top_k,
    )
    save_json(analyzer.to_dict(report), f"outputs/error_analysis_{split}.json")
    click.echo(f"Error analysis saved to outputs/error_analysis_{split}.json")


@cli.command()
@click.option("--model-dir", required=True, help="Path to saved model directory.")
@click.option("--text", default=None, help="Abstract text to classify.")
@click.option("--input-csv", default=None, help="CSV file for batch prediction.")
@click.option("--output-csv", default="outputs/predictions/results.csv", help="Output CSV path.")
def predict(model_dir: str, text: str | None, input_csv: str | None, output_csv: str) -> None:
    """Predict labels for a single abstract or batch from CSV."""
    setup_logging("INFO")

    if text is None and input_csv is None:
        raise click.UsageError("Provide either --text or --input-csv")

    predictor = Predictor(model_dir)

    if text is not None:
        result = predictor.predict(text)
        click.echo("\nPredicted Labels: " + ", ".join(result["labels"]))
        click.echo("\nProbabilities:")
        for label, prob in sorted(result["probabilities"].items(), key=lambda x: -x[1]):
            bar = "█" * int(prob * 30)
            click.echo(f"  {label:30s} {prob:.4f} {bar}")
    else:
        batch = BatchPredictor(predictor)
        batch.predict_csv(input_csv, output_csv)
        click.echo(f"Batch predictions saved to {output_csv}")


@cli.command()
@click.option("--model-dir", required=True, help="Path to saved model directory.")
@click.option("--output-dir", default="outputs/figures", help="Output directory for plots.")
@click.option("--config", default="configs/default.yaml", help="Path to config file.")
def visualize(model_dir: str, output_dir: str, config: str) -> None:
    """Generate visualization plots."""
    cfg = load_config(config)
    setup_logging(cfg.logging.level, cfg.logging.log_file)

    # Training curves from history
    history_path = Path("outputs/logs/training_history.json")
    if history_path.exists():
        history = load_json(history_path)
        plot_training_curves(history, output_dir, cfg.visualization.dpi)
        click.echo("Training curves plotted.")

    # Label distribution
    datamodule = ArXivDataModule(cfg)
    datamodule.setup()
    plot_label_distribution(
        datamodule.get_split_df("train"),
        datamodule.get_split_df("val"),
        datamodule.get_split_df("test"),
        output_dir=output_dir,
        dpi=cfg.visualization.dpi,
    )
    plot_label_cooccurrence(
        datamodule.get_split_df("train"),
        output_dir=output_dir,
        dpi=cfg.visualization.dpi,
    )
    click.echo("Label plots generated.")

    # Per-label metrics
    metrics_path = Path("outputs/metrics_test.json")
    if metrics_path.exists():
        metrics = load_json(metrics_path)
        plot_per_label_metrics(
            metrics.get("per_label_f1", {}),
            metrics.get("per_label_precision", {}),
            metrics.get("per_label_recall", {}),
            output_dir=output_dir,
            dpi=cfg.visualization.dpi,
        )

    # t-SNE embeddings
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SciBERTClassifier.load(model_dir, device=device)
    model.eval()

    test_loader = datamodule.test_dataloader()
    embeddings_list = []

    with torch.no_grad():
        for batch in test_loader:
            emb = model.get_embeddings(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            embeddings_list.append(emb.cpu().numpy())

    test_df = datamodule.get_split_df("test")
    labels_list = [l.split("|") for l in test_df["labels"].tolist()]

    all_embeddings = np.concatenate(embeddings_list)
    plot_tsne_embeddings(
        all_embeddings, labels_list, output_dir,
        perplexity=cfg.visualization.tsne_perplexity,
        n_samples=cfg.visualization.tsne_n_samples,
        dpi=cfg.visualization.dpi,
    )
    plot_umap_embeddings(
        all_embeddings, labels_list, output_dir,
        n_samples=cfg.visualization.tsne_n_samples,
        dpi=cfg.visualization.dpi,
    )
    click.echo(f"All visualizations saved to {output_dir}")


@cli.command(name="run-experiment")
@click.option("--config", default="configs/default.yaml", help="Path to config file.")
@click.option("--override", "-o", multiple=True, help="Dot-notation config overrides.")
@click.option("--skip-download", is_flag=True, help="Skip Kaggle download step.")
def run_experiment(config: str, override: tuple[str, ...], skip_download: bool) -> None:
    """Run full pipeline: preprocess -> train -> evaluate -> visualize."""
    ctx = click.get_current_context()

    click.echo("=" * 60)
    click.echo("STEP 1/4: Preprocessing")
    click.echo("=" * 60)
    ctx.invoke(preprocess, config=config, skip_download=skip_download)

    click.echo("\n" + "=" * 60)
    click.echo("STEP 2/4: Training")
    click.echo("=" * 60)
    ctx.invoke(train, config=config, override=override)

    model_dir = "outputs/checkpoints/best"

    click.echo("\n" + "=" * 60)
    click.echo("STEP 3/4: Evaluation")
    click.echo("=" * 60)
    ctx.invoke(evaluate, model_dir=model_dir, split="test", config=config)

    click.echo("\n" + "=" * 60)
    click.echo("STEP 4/4: Visualization")
    click.echo("=" * 60)
    ctx.invoke(visualize, model_dir=model_dir, output_dir="outputs/figures", config=config)

    click.echo("\n" + "=" * 60)
    click.echo("Experiment complete!")
    click.echo("=" * 60)


if __name__ == "__main__":
    cli()
