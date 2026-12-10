"""Formats analytical results into clear natural language responses."""

from collections import Counter
from typing import Dict, Any
import pandas as pd


class ResponseGenerator:
    """Generates human-readable conversational responses for NewsBot 2.0."""

    def format_search_results(self, matches: pd.DataFrame, query: str) -> str:
        if matches.empty:
            return f"No matching articles found for '{query}'."

        lines = [f"Found {len(matches)} relevant articles for '{query}':"]
        for idx, (_, row) in enumerate(matches.iterrows(), start=1):
            snippet = str(row["content"])[:140].replace("\n", " ") + "..."
            tone = row.get("emotional_tone", "N/A")
            sim = row.get("similarity_score", 0.0)
            lines.append(
                f"{idx}. [{row['category'].upper()} | Tone: {tone} | Match: {sim:.2f}] {snippet}"
            )
        return "\n".join(lines)

    def format_sentiment_summary(self, df: pd.DataFrame, filters: Dict[str, Any]) -> str:
        if df.empty or "emotional_tone" not in df.columns:
            return "Sentiment data is unavailable for the selected filter."
        scope = filters["category"].upper() if filters["category"] else "ALL CATEGORIES"
        dist = (df["emotional_tone"].value_counts(normalize=True) * 100).round(1).to_dict()
        avg_score = df["compound_sentiment"].mean()
        return (
            f"Sentiment Breakdown ({scope}, n={len(df)}):\n"
            f"- Distribution: {dist}\n"
            f"- Average Compound Polarity: {avg_score:+.3f}"
        )

    def format_topic_summary(self, df: pd.DataFrame, filters: Dict[str, Any]) -> str:
        if df.empty or "dominant_topic" not in df.columns:
            return "Topic cluster assignments are not yet computed on this dataset."
        scope = filters["category"].upper() if filters["category"] else "ALL CATEGORIES"
        counts = df["dominant_topic"].value_counts().head(5).to_dict()
        return f"Top Topic Clusters in {scope}: {counts}"

    def format_entity_summary(self, df: pd.DataFrame, query: str) -> str:
        for label in ["ORG", "PERSON", "GPE"]:
            if label in df.columns:
                all_items = [item for sub in df[label] if isinstance(sub, list) for item in sub]
                if all_items:
                    top_5 = Counter(all_items).most_common(5)
                    formatted = ", ".join(f"{k} ({v})" for k, v in top_5)
                    return f"Top Mentioned {label} Entities: {formatted}"
        return "No named entities indexed yet. Run NER extraction first."

    def format_article_summary(self, summary: str) -> str:
        return f"Executive Summary:\n{summary}"
