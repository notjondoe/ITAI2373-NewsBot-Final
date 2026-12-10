"""Plotting utilities for classification, sentiment, NER, and topic evolution."""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


class NewsVisualizer:
    """Generates publication-ready charts for reports and notebooks."""

    def __init__(self, style: str = "whitegrid"):
        sns.set_theme(style=style)

    def plot_category_distribution(self, df: pd.DataFrame, save_path: str | Path | None = None):
        fig, ax = plt.subplots(figsize=(8, 5))
        order = df["category"].value_counts().index
        sns.countplot(data=df, x="category", order=order, hue="category", palette="viridis", legend=False, ax=ax)
        ax.set_title("Article Count by News Category")
        ax.set_xlabel("Category")
        ax.set_ylabel("Articles")
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=200)
        return fig

    def plot_sentiment_by_category(self, df: pd.DataFrame, save_path: str | Path | None = None):
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.boxplot(data=df, x="category", y="compound_sentiment", hue="category", palette="Set2", legend=False, ax=ax)
        ax.axhline(0, color="red", linestyle="--", alpha=0.6)
        ax.set_title("Sentiment Polarity Distribution Across Categories")
        ax.set_xlabel("Category")
        ax.set_ylabel("Compound Sentiment (-1 to +1)")
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=200)
        return fig

    def plot_topic_evolution(self, evolution_df: pd.DataFrame, save_path: str | Path | None = None):
        fig, ax = plt.subplots(figsize=(10, 5))
        topic_cols = [c for c in evolution_df.columns if c.startswith("Topic_")]
        for col in topic_cols:
            ax.plot(evolution_df["period"], evolution_df[col], marker="o", label=col)
        ax.set_title("Latent Topic Prevalence Evolution Across Corpus Windows")
        ax.set_xlabel("Time / Corpus Period")
        ax.set_ylabel("Mean Topic Weight")
        ax.legend()
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=200)
        return fig
