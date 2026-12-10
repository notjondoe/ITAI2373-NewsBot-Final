"""Intent classification for NewsBot 2.0 conversational queries."""

from typing import Dict, Any
import re


class IntentClassifier:
    """Classifies natural language user queries into structured analytical intents."""

    INTENT_PATTERNS = {
        "export_report": [r"\bexport\b", r"\breport\b", r"\bsave\b", r"\bdownload\b", r"\bcsv\b"],
        "summarize": [r"\bsummariz", r"\bsummary\b", r"\btldr\b", r"\bbrief\b", r"\bshorten\b"],
        "translate": [r"\btranslat", r"\bspanish\b", r"\bfrench\b", r"\bgerman\b", r"\blanguage\b"],
        "topic_trends": [r"\btopic", r"\btrend", r"\btheme", r"\bcluster", r"\bemerging\b"],
        "sentiment_analysis": [r"\bsentiment\b", r"\bpositive\b", r"\bnegative\b", r"\btone\b", r"\bmood\b"],
        "entity_lookup": [r"\bwho\b", r"\bcompany\b", r"\borganization\b", r"\bperson\b", r"\bentity\b", r"\bentities\b", r"\bmention"],
        "search_news": [r"\bshow\b", r"\bfind\b", r"\bsearch\b", r"\barticles?\b", r"\bnews\b", r"\babout\b"],
    }

    CATEGORIES = ["business", "entertainment", "politics", "sport", "tech"]
    SENTIMENTS = ["positive", "negative", "neutral"]

    def classify(self, query: str) -> Dict[str, Any]:
        """Return detected intent, confidence, and extracted slot filters."""
        q_lower = query.lower().strip()
        matched_intent = "search_news"
        best_hits = 0

        for intent, patterns in self.INTENT_PATTERNS.items():
            hits = sum(1 for pat in patterns if re.search(pat, q_lower))
            if hits > best_hits:
                best_hits = hits
                matched_intent = intent

        detected_category = next((c for c in self.CATEGORIES if c in q_lower), None)
        detected_sentiment = next((s for s in self.SENTIMENTS if s in q_lower), None)

        confidence = min(0.98, 0.65 + 0.15 * best_hits) if best_hits > 0 else 0.60

        return {
            "intent": matched_intent,
            "confidence": round(confidence, 2),
            "filters": {
                "category": detected_category,
                "sentiment": detected_sentiment,
            },
            "raw_query": query,
        }
