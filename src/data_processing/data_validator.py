"""Data quality validation and dataset loading utilities."""

import logging
from pathlib import Path
from typing import Dict, Any
import pandas as pd

logger = logging.getLogger(__name__)


class DataValidator:
    """Validates news datasets for schema integrity, missing values, and duplicates."""

    REQUIRED_COLUMNS = {"content", "category"}

    def __init__(self, min_text_length: int = 30):
        self.min_text_length = min_text_length

    def load_bbc_dataset(self, train_csv_path: str | Path) -> pd.DataFrame:
        """
        Load ground-truth labeled BBC News dataset.
        Note: Avoids merging Kaggle's unlabelled test set + dummy sample submission
        which caused label noise in the midterm baseline.
        """
        df = pd.read_csv(train_csv_path)
        column_map = {}
        if "Text" in df.columns:
            column_map["Text"] = "content"
        if "Category" in df.columns:
            column_map["Category"] = "category"
        if "ArticleId" in df.columns:
            column_map["ArticleId"] = "article_id"

        df = df.rename(columns=column_map)
        return self.validate_and_clean(df)

    def validate_and_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run data quality checks and return a clean, index-reset DataFrame."""
        missing_cols = self.REQUIRED_COLUMNS - set(df.columns)
        if missing_cols:
            raise ValueError(f"Dataset missing required columns: {missing_cols}")

        initial_count = len(df)
        clean_df = df.dropna(subset=["content", "category"]).copy()
        clean_df["content"] = clean_df["content"].astype(str).str.strip()
        clean_df["category"] = clean_df["category"].astype(str).str.strip().str.lower()

        clean_df = clean_df[clean_df["content"].str.len() >= self.min_text_length]
        clean_df = clean_df.drop_duplicates(subset=["content"]).reset_index(drop=True)

        if "article_id" not in clean_df.columns:
            clean_df["article_id"] = range(1, len(clean_df) + 1)

        logger.info(
            "Validated dataset: %d -> %d clean articles.", initial_count, len(clean_df)
        )
        return clean_df

    def get_quality_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate summary statistics on dataset health."""
        return {
            "total_rows": len(df),
            "null_counts": df.isnull().sum().to_dict(),
            "category_distribution": df["category"].value_counts().to_dict(),
            "avg_char_length": round(df["content"].str.len().mean(), 2),
            "avg_word_count": round(df["content"].str.split().str.len().mean(), 2),
        }
