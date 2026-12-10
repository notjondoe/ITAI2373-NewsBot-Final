"""Semantic embeddings, cosine similarity search, and query expansion."""

from typing import List
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class SemanticEmbedder:
    """Encodes news articles into dense vectors for semantic search and query expansion."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.corpus_embeddings: np.ndarray | None = None
        self.corpus_df: pd.DataFrame | None = None

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode a list of texts into normalized 384-dimensional embeddings."""
        return self.model.encode(
            [str(t) for t in texts],
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

    def index_corpus(self, df: pd.DataFrame, text_col: str = "content") -> np.ndarray:
        """Compute and store embeddings for a news DataFrame."""
        self.corpus_df = df.reset_index(drop=True).copy()
        self.corpus_embeddings = self.encode(self.corpus_df[text_col].tolist())
        return self.corpus_embeddings

    def semantic_search(
        self, query: str, top_k: int = 5, category_filter: str | None = None
    ) -> pd.DataFrame:
        """Retrieve the top-K semantically closest articles to a natural language query."""
        if self.corpus_embeddings is None or self.corpus_df is None:
            raise RuntimeError("Call index_corpus() before running semantic_search().")

        query_vec = self.encode([query])
        scores = cosine_similarity(query_vec, self.corpus_embeddings)[0]

        results_df = self.corpus_df.copy()
        results_df["similarity_score"] = np.round(scores, 4)

        if category_filter:
            results_df = results_df[
                results_df["category"].str.lower() == category_filter.lower()
            ]

        return results_df.sort_values(by="similarity_score", ascending=False).head(top_k)

    def expand_query(self, query: str, vocabulary: List[str], top_n: int = 5) -> List[str]:
        """Expand a search query with semantically related terms from the corpus vocabulary."""
        if not vocabulary:
            return [query]
        query_vec = self.encode([query])
        vocab_subset = vocabulary[:2000]
        vocab_vecs = self.encode(vocab_subset)
        sims = cosine_similarity(query_vec, vocab_vecs)[0]
        top_idx = np.argsort(sims)[::-1][:top_n]
        return [vocab_subset[i] for i in top_idx if vocab_subset[i].lower() not in query.lower()]
