"""TF-IDF, Chi-Square term selection, POS, and syntactic feature extraction."""

from typing import Dict, List, Iterable
import numpy as np
import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2


class FeatureExtractor:
    """Extracts lexical (TF-IDF) and grammatical/syntactic features from articles."""

    def __init__(self, tfidf_params: Dict | None = None, spacy_model: str = "en_core_web_sm"):
        default_params = {
            "sublinear_tf": True,
            "min_df": 5,
            "norm": "l2",
            "ngram_range": (1, 2),
            "stop_words": "english",
        }
        if tfidf_params:
            default_params.update(tfidf_params)

        self.vectorizer = TfidfVectorizer(**default_params)
        self.nlp = spacy.load(spacy_model)
        self.is_fitted = False

    def fit_transform_tfidf(self, processed_texts: pd.Series | List[str]) -> np.ndarray:
        """Fit TF-IDF vectorizer on processed texts and return dense feature matrix."""
        matrix = self.vectorizer.fit_transform(processed_texts).toarray()
        self.is_fitted = True
        return matrix

    def transform_tfidf(self, processed_texts: pd.Series | List[str]) -> np.ndarray:
        """Transform unseen texts using the fitted TF-IDF vectorizer."""
        if not self.is_fitted:
            raise RuntimeError("FeatureExtractor must be fitted before calling transform_tfidf.")
        return self.vectorizer.transform(processed_texts).toarray()

    def get_feature_names(self) -> np.ndarray:
        """Return vocabulary feature names."""
        return np.array(self.vectorizer.get_feature_names_out())

    def get_top_chi2_terms(
        self, features: np.ndarray, labels: pd.Series, top_n: int = 10
    ) -> Dict[str, List[str]]:
        """Identify top N chi-square correlated n-grams per category."""
        feature_names = self.get_feature_names()
        top_terms_by_cat = {}
        for category in sorted(labels.unique()):
            mask = labels == category
            chi2_scores, _ = chi2(features, mask)
            top_indices = np.argsort(chi2_scores)[::-1][:top_n]
            top_terms_by_cat[category] = feature_names[top_indices].tolist()
        return top_terms_by_cat

    def extract_linguistic_features(self, texts: Iterable[str], max_chars: int = 1000) -> pd.DataFrame:
        """Extract Module 4 (POS counts) and Module 5 (Dependency roles) in a single pass."""
        records = []
        truncated = [str(t)[:max_chars] if isinstance(t, str) else "" for t in texts]
        for doc in self.nlp.pipe(truncated, batch_size=64):
            records.append(
                {
                    "noun_count": sum(1 for t in doc if t.pos_ == "NOUN"),
                    "verb_count": sum(1 for t in doc if t.pos_ == "VERB"),
                    "adj_count": sum(1 for t in doc if t.pos_ == "ADJ"),
                    "adv_count": sum(1 for t in doc if t.pos_ == "ADV"),
                    "subject_count": sum(1 for t in doc if t.dep_ in ("nsubj", "nsubjpass")),
                    "object_count": sum(1 for t in doc if t.dep_ in ("dobj", "pobj")),
                }
            )
        return pd.DataFrame(records)
