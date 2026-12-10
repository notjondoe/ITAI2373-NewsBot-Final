"""Text cleaning, normalization, tokenization, and lemmatization pipeline."""

import re
import subprocess
import sys
from typing import List, Iterable
import spacy


class TextPreprocessor:
    """End-to-end NLP text preprocessing pipeline built on spaCy."""

    def __init__(self, model_name: str = "en_core_web_sm"):
        self.model_name = model_name
        self.nlp = self._load_spacy_model(model_name)

    @staticmethod
    def _load_spacy_model(model_name: str):
        try:
            return spacy.load(model_name)
        except OSError:
            subprocess.run(
                [sys.executable, "-m", "spacy", "download", model_name],
                check=True,
            )
            return spacy.load(model_name)

    def clean_and_normalize(self, text: str) -> str:
        """Remove URLs, HTML tags, contractions, punctuation, and extra whitespace."""
        if not isinstance(text, str):
            return ""

        text = text.lower()
        text = re.sub(r"http\S+|www\.\S+|https\S+", "", text)
        text = re.sub(r"<.*?>", "", text)
        text = re.sub(r"’s\b|'s\b", "", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize_and_lemmatize(self, cleaned_text: str) -> str:
        """Tokenize, remove stopwords/short tokens, and lemmatize."""
        if not cleaned_text:
            return ""
        doc = self.nlp(cleaned_text)
        tokens = [
            token.lemma_
            for token in doc
            if not token.is_stop and not token.is_punct and len(token.lemma_.strip()) > 1
        ]
        return " ".join(tokens)

    def preprocess_text(self, raw_text: str) -> str:
        """Process a single raw article into a lemmatized string."""
        cleaned = self.clean_and_normalize(raw_text)
        return self.tokenize_and_lemmatize(cleaned)

    def preprocess_batch(self, texts: Iterable[str], batch_size: int = 64) -> List[str]:
        """Efficiently preprocess an iterable of documents using spaCy pipe."""
        cleaned_texts = [self.clean_and_normalize(t) for t in texts]
        processed_docs = []
        for doc in self.nlp.pipe(cleaned_texts, batch_size=batch_size):
            tokens = [
                token.lemma_
                for token in doc
                if not token.is_stop
                and not token.is_punct
                and len(token.lemma_.strip()) > 1
            ]
            processed_docs.append(" ".join(tokens))
        return processed_docs
