"""Automatic language identification for multilingual news streams."""

from typing import Dict, Any, List
import pandas as pd
from langdetect import detect_langs, DetectorFactory

DetectorFactory.seed = 42


class LanguageDetector:
    """Identifies the primary language and confidence score of news texts."""

    LANGUAGE_NAMES = {
        "en": "English",
        "es": "Spanish",
        "fr": "French",
        "de": "German",
        "it": "Italian",
        "pt": "Portuguese",
        "nl": "Dutch",
        "ru": "Russian",
        "ja": "Japanese",
        "zh-cn": "Chinese (Simplified)",
        "ar": "Arabic",
    }

    def detect(self, text: str) -> Dict[str, Any]:
        """Detect language ISO code, full name, and probability."""
        clean = str(text).strip()
        if len(clean) < 10:
            return {"lang_code": "unknown", "language": "Unknown", "confidence": 0.0}

        try:
            candidates = detect_langs(clean[:1000])
            top = candidates[0]
            code = top.lang
            return {
                "lang_code": code,
                "language": self.LANGUAGE_NAMES.get(code, code.upper()),
                "confidence": round(float(top.prob), 4),
            }
        except Exception:
            return {"lang_code": "unknown", "language": "Unknown", "confidence": 0.0}

    def detect_batch(self, texts: List[str] | pd.Series) -> pd.DataFrame:
        """Run language detection across a batch of articles."""
        return pd.DataFrame([self.detect(t) for t in texts])
