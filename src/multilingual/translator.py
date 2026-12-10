"""Multilingual translation integration for cross-language news access."""

from typing import List
from deep_translator import GoogleTranslator


class NewsTranslator:
    """Translates news headlines and articles into a target language."""

    def __init__(self, target_lang: str = "en"):
        self.target_lang = target_lang

    def translate(self, text: str, source_lang: str = "auto", target_lang: str | None = None) -> str:
        """Translate text safely, handling 4,500-character API limits by chunking."""
        dest = target_lang or self.target_lang
        clean = str(text).strip()
        if not clean or source_lang == dest:
            return clean

        try:
            translator = GoogleTranslator(source=source_lang, target=dest)
            if len(clean) <= 4500:
                return translator.translate(clean)

            chunks = [clean[i : i + 4000] for i in range(0, len(clean), 4000)]
            translated_chunks = [translator.translate(chunk) for chunk in chunks]
            return " ".join(translated_chunks)
        except Exception as exc:
            return f"[Translation fallback — original text]: {clean} ({exc})"

    def translate_batch(
        self, texts: List[str], source_lang: str = "auto", target_lang: str | None = None
    ) -> List[str]:
        """Translate a list of texts."""
        return [self.translate(t, source_lang=source_lang, target_lang=target_lang) for t in texts]
