"""Cross-lingual coverage comparison and regional framing analysis."""

from typing import List, Dict, Any
import pandas as pd
from .language_detector import LanguageDetector
from .translator import NewsTranslator
from ..analysis.sentiment_analyzer import SentimentAnalyzer
from ..analysis.ner_extractor import NERExtractor


class CrossLingualAnalyzer:
    """Compares sentiment, entities, and regional framing across multilingual news sources."""

    REGIONAL_CONTEXT_MAP = {
        "en": "Anglophone / UK-US International Press",
        "es": "Spanish-Language / Ibero-American Press",
        "fr": "Francophone / European-African Press",
        "de": "German-Language / Central European Press",
        "pt": "Lusophone / Brazilian-Portuguese Press",
        "it": "Italian / Mediterranean Press",
    }

    def __init__(self):
        self.detector = LanguageDetector()
        self.translator = NewsTranslator(target_lang="en")
        self.sentiment = SentimentAnalyzer()
        self.ner = NERExtractor()

    def compare_coverage(self, articles: List[str]) -> pd.DataFrame:
        """Detect language, translate non-English articles to English, and compare framing."""
        rows: List[Dict[str, Any]] = []
        for idx, raw_text in enumerate(articles):
            lang_info = self.detector.detect(raw_text)
            code = lang_info["lang_code"]
            en_text = (
                raw_text
                if code == "en"
                else self.translator.translate(raw_text, source_lang=code, target_lang="en")
            )
            sent_info = self.sentiment.analyze_text(en_text)
            ent_info = self.ner.extract_entities(en_text)

            rows.append(
                {
                    "source_id": idx + 1,
                    "detected_language": lang_info["language"],
                    "lang_code": code,
                    "regional_context": self.REGIONAL_CONTEXT_MAP.get(
                        code, f"International ({lang_info['language']}) Media"
                    ),
                    "english_translation": en_text,
                    "compound_sentiment": sent_info["compound_sentiment"],
                    "emotional_tone": sent_info["emotional_tone"],
                    "key_entities": ent_info["ORG"][:3] + ent_info["GPE"][:3] + ent_info["PERSON"][:3],
                }
            )

        return pd.DataFrame(rows)
