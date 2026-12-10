"""Abstractive and extractive news article summarization."""

from typing import List
import re
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class ArticleSummarizer:
    """Generates concise summaries of news articles using DistilBART with extractive fallback."""

    def __init__(self, model_name: str = "sshleifer/distilbart-cnn-12-6"):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None

    def _load_model(self) -> None:
        if self.model is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
            self.model.eval()

    def summarize(
        self,
        text: str,
        max_length: int = 120,
        min_length: int = 35,
        use_abstractive: bool = True,
    ) -> str:
        """Summarize a single news article."""
        clean_text = str(text).strip()
        if len(clean_text.split()) <= min_length:
            return clean_text

        if use_abstractive:
            try:
                self._load_model()
                inputs = self.tokenizer(
                    clean_text,
                    max_length=1024,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.device)

                with torch.no_grad():
                    summary_ids = self.model.generate(
                        inputs["input_ids"],
                        num_beams=4,
                        max_length=max_length,
                        min_length=min_length,
                        early_stopping=True,
                    )
                return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()
            except Exception:
                return self._extractive_fallback(clean_text, n_sentences=3)

        return self._extractive_fallback(clean_text, n_sentences=3)

    @staticmethod
    def _extractive_fallback(text: str, n_sentences: int = 3) -> str:
        """Select top lead sentences as a fast extractive baseline."""
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 15]
        if not sentences:
            return text[:300]
        return " ".join(sentences[:n_sentences])

    def summarize_batch(self, texts: List[str], max_length: int = 120, min_length: int = 35) -> List[str]:
        """Summarize a list of articles."""
        return [self.summarize(t, max_length=max_length, min_length=min_length) for t in texts]
