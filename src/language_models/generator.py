"""Contextual content enhancement and automated intelligence brief generation."""

from typing import Dict, Any, List
import pandas as pd


class ContentGenerator:
    """Generates structured analytical briefs, headlines, and contextual enhancements."""

    CATEGORY_CONTEXT = {
        "business": "Macroeconomic, corporate earnings, market valuation, and financial policy developments.",
        "entertainment": "Film, music, television, award ceremonies, and cultural industry coverage.",
        "politics": "Government legislation, elections, public policy, and international diplomacy.",
        "sport": "Competitive athletics, tournament outcomes, player transfers, and coaching updates.",
        "tech": "Software innovation, cybersecurity, consumer hardware, and digital transformation.",
    }

    def enhance_article(
        self,
        text: str,
        category: str,
        confidence: float,
        sentiment: Dict[str, Any],
        entities: Dict[str, List[str]],
        summary: str,
        topic_words: List[str] | None = None,
    ) -> Dict[str, Any]:
        """Enrich a single article with domain context, key takeaways, and entity highlights."""
        cat_lower = category.lower()
        domain_note = self.CATEGORY_CONTEXT.get(
            cat_lower, "General news coverage across public-interest domains."
        )

        key_orgs = ", ".join(dict.fromkeys(entities.get("ORG", [])[:4])) or "None identified"
        key_people = ", ".join(dict.fromkeys(entities.get("PERSON", [])[:4])) or "None identified"
        key_places = ", ".join(dict.fromkeys(entities.get("GPE", [])[:4])) or "None identified"
        theme_str = ", ".join(topic_words[:5]) if topic_words else "General coverage"

        brief = (
            f"[{category.upper()} | Confidence: {confidence:.1%} | Tone: {sentiment.get('emotional_tone', 'Neutral')}]\n"
            f"Summary: {summary}\n"
            f"Domain Context: {domain_note}\n"
            f"Latent Theme Keywords: {theme_str}\n"
            f"Key Actors — People: {key_people} | Organizations: {key_orgs} | Locations: {key_places}"
        )

        return {
            "executive_brief": brief,
            "domain_context": domain_note,
            "word_count": len(str(text).split()),
            "reading_time_min": max(1, round(len(str(text).split()) / 200)),
        }

    def generate_corpus_insights(self, df: pd.DataFrame) -> str:
        """Synthesize high-level patterns across an analyzed news DataFrame."""
        total = len(df)
        lines = [f"=== NewsBot 2.0 Intelligence Report ({total} Articles Analyzed) ==="]

        if "category" in df.columns:
            top_cat = df["category"].value_counts().idxmax()
            top_pct = df["category"].value_counts(normalize=True).max() * 100
            lines.append(f"- Dominant Coverage Area: {top_cat.title()} ({top_pct:.1f}% of corpus)")

        if "emotional_tone" in df.columns:
            tone_dist = (df["emotional_tone"].value_counts(normalize=True) * 100).round(1).to_dict()
            lines.append(f"- Sentiment Breakdown: {tone_dist}")

        if "dominant_topic" in df.columns:
            top_topic = df["dominant_topic"].value_counts().idxmax()
            lines.append(f"- Most Active Latent Topic Cluster: Topic #{top_topic}")

        return "\n".join(lines)
