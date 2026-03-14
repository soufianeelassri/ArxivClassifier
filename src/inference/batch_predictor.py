"""Batch inference over CSV files.

Reads abstracts from a CSV file, runs predictions, and writes results.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.inference.predictor import Predictor
from src.utils.logging import get_logger

logger = get_logger(__name__)


class BatchPredictor:
    """Run batch predictions on CSV files.

    Args:
        predictor: Initialized Predictor instance.
    """

    def __init__(self, predictor: Predictor) -> None:
        self.predictor = predictor

    def predict_csv(
        self,
        input_path: str,
        output_path: str,
        text_column: str = "abstract",
        batch_size: int = 32,
    ) -> pd.DataFrame:
        """Run predictions on a CSV file and save results.

        Args:
            input_path: Path to input CSV with text column.
            output_path: Path to output CSV with predictions added.
            text_column: Column name containing abstract text.
            batch_size: Batch size for inference.

        Returns:
            DataFrame with added prediction columns.
        """
        df = pd.read_csv(input_path)

        if text_column not in df.columns:
            raise ValueError(
                f"Column '{text_column}' not found. "
                f"Available: {list(df.columns)}"
            )

        texts = df[text_column].fillna("").tolist()
        logger.info(f"Running batch prediction on {len(texts)} samples...")

        # Predict in batches
        all_results = self.predictor.predict_batch(texts, batch_size=batch_size)

        # Add results to dataframe
        df["predicted_labels"] = ["|".join(r["labels"]) for r in all_results]

        # Add per-label probabilities as separate columns
        for label_name in self.predictor.label_names:
            df[f"prob_{label_name}"] = [
                r["probabilities"].get(label_name, 0.0) for r in all_results
            ]

        # Save
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

        logger.info(f"Predictions saved to {output_path}")
        return df
