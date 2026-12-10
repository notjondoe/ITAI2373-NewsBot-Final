"""Article-level and intra-article sentiment evolution analyzer."""

from typing import Dict, Any, List
import nltk
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer


class SentimentAnalyzer:
    """Analyzes emotional polarity and narrative sentiment shifts across news text."""

    def __init__(self):
        try:
            self.sia = SentimentIntensityAnalyzer()
        except LookupError:
            nltk.download("vader_lexicon", quiet=True)
            self.sia = SentimentIntensityAnalyzer()

    def analyze_text(self, text: str) -> Dict[str, Any]:
        """Compute polarity scores and discrete emotional tone label."""
        text_str = str(text) if isinstance(text, str) else ""
        scores = self.sia.polarity_scores(text_str)
        compound = scores["compound"]

        if compound >= 0.05:
            tone = "Positive"
        elif compound <= -0.05:
            tone = "Negative"
        else:
            tone = "Neutral"

        return {
            "compound_sentiment": round(compound, 4),
            "positive_score": round(scores["pos"], 4),
            "neutral_score": round(scores["neu"], 4),
            "negative_score": round(scores["neg"], 4),
            "emotional_tone": tone,
        }

    def analyze_batch(self, texts: pd.Series | List[str]) -> pd.DataFrame:
        """Analyze sentiment for a collection of articles."""
        return pd.DataFrame([self.analyze_text(t) for t in texts])

    def track_sentiment_evolution(self, text: str, n_segments: int = 3) -> Dict[str, Any]:
        """Split an article into sequential segments to track emotional tone evolution."""
        sentences = [s.strip() for s in str(text).split(".") if len(s.strip()) > 5]
        if not sentences:
            return {"trajectory": [0.0] * n_segments, "shift": 0.0, "trend": "Flat"}

        chunk_size = max(1, len(sentences) // n_segments)
        trajectory = []
        for i in range(n_segments):
            start = i * chunk_size
            end = len(sentences) if i == n_segments - 1 else (i + 1) * chunk_size
            segment_text = ". ".join(sentences[start:end])
            score = self.sia.polarity_scores(segment_text)["compound"] if segment_text else 0.0
            trajectory.append(round(score, 4))

        shift = round(trajectory[-1] - trajectory[0], 4)
        if shift > 0.15:
            trend = "Improving"
        elif shift < -0.15:
            trend = "Deteriorating"
        else:
            trend = "Stable"

        return {"trajectory": trajectory, "shift": shift, "trend": trend}
