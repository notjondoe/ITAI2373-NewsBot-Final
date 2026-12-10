"""Topic Modeling (LDA & NMF), Topic Evolution, Clustering, and Visualization."""

from pathlib import Path
from typing import List, Dict
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


class TopicModeler:
    """Discovers latent news themes using LDA or NMF and tracks topic trends."""

    def __init__(self, n_topics: int = 5, method: str = "lda", random_state: int = 42):
        self.n_topics = n_topics
        self.method = method.lower()
        self.random_state = random_state
        self.model = None
        self.vectorizer = None
        self.doc_topic_matrix: np.ndarray | None = None

        if self.method == "lda":
            self.vectorizer = CountVectorizer(max_df=0.90, min_df=5, stop_words="english")
            self.model = LatentDirichletAllocation(
                n_components=n_topics,
                max_iter=15,
                learning_method="online",
                random_state=random_state,
            )
        elif self.method == "nmf":
            self.vectorizer = TfidfVectorizer(max_df=0.90, min_df=5, stop_words="english")
            self.model = NMF(
                n_components=n_topics,
                random_state=random_state,
                init="nndsvda",
                max_iter=300,
            )
        else:
            raise ValueError("Unsupported method. Choose 'lda' or 'nmf'.")

    def fit_transform(self, documents: pd.Series | List[str]) -> np.ndarray:
        """Train topic model on preprocessed documents and return topic distributions."""
        dtm = self.vectorizer.fit_transform(documents)
        self.doc_topic_matrix = self.model.fit_transform(dtm)
        return self.doc_topic_matrix

    def transform(self, documents: pd.Series | List[str]) -> np.ndarray:
        """Infer topic distributions for unseen documents."""
        if self.doc_topic_matrix is None:
            raise RuntimeError("TopicModeler must be fitted before transform().")
        dtm = self.vectorizer.transform(documents)
        return self.model.transform(dtm)

    def get_topic_words(self, topic_id: int, n_words: int = 10) -> List[str]:
        """Get top N representative keywords for a specific topic."""
        if self.doc_topic_matrix is None:
            raise RuntimeError("TopicModeler must be fitted first.")
        feature_names = self.vectorizer.get_feature_names_out()
        topic_weights = self.model.components_[topic_id]
        top_indices = np.argsort(topic_weights)[::-1][:n_words]
        return [str(feature_names[i]) for i in top_indices]

    def get_all_topics(self, n_words: int = 10) -> Dict[int, List[str]]:
        """Return dictionary mapping each topic ID to its top words."""
        return {t: self.get_topic_words(t, n_words) for t in range(self.n_topics)}

    def assign_clusters(self, documents: pd.Series | List[str] | None = None) -> pd.DataFrame:
        """Assign each article to its dominant topic cluster with confidence score."""
        dist = self.transform(documents) if documents is not None else self.doc_topic_matrix
        if dist is None:
            raise RuntimeError("No topic distribution available.")

        row_sums = dist.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        norm_dist = dist / row_sums

        dominant_topics = np.argmax(norm_dist, axis=1)
        confidences = np.max(norm_dist, axis=1)
        return pd.DataFrame(
            {
                "dominant_topic": dominant_topics,
                "topic_confidence": np.round(confidences, 4),
            }
        )

    def track_topic_evolution(
        self, timestamps: pd.Series | None = None, n_periods: int = 5
    ) -> pd.DataFrame:
        """Track topic prevalence across chronological periods or corpus slices."""
        if self.doc_topic_matrix is None:
            raise RuntimeError("TopicModeler must be fitted first.")

        df_topics = pd.DataFrame(
            self.doc_topic_matrix,
            columns=[f"Topic_{i}" for i in range(self.n_topics)],
        )

        if timestamps is not None:
            df_topics["period"] = pd.to_datetime(timestamps).dt.to_period("M").astype(str)
        else:
            df_topics["period"] = pd.qcut(
                range(len(df_topics)), q=n_periods, labels=[f"Period_{i+1}" for i in range(n_periods)]
            )

        return df_topics.groupby("period", observed=False).mean().reset_index()

    def visualize_topics(self, output_html: str | Path | None = None):
        """Create an interactive Plotly bar chart of top terms across discovered topics."""
        if self.doc_topic_matrix is None:
            raise RuntimeError("TopicModeler must be fitted first.")

        feature_names = self.vectorizer.get_feature_names_out()
        rows = []
        for topic_id in range(self.n_topics):
            weights = self.model.components_[topic_id]
            top_idx = np.argsort(weights)[::-1][:8]
            for idx in top_idx:
                rows.append(
                    {
                        "Topic": f"Topic {topic_id}",
                        "Term": feature_names[idx],
                        "Weight": round(float(weights[idx]), 4),
                    }
                )

        df_viz = pd.DataFrame(rows)
        fig = px.bar(
            df_viz,
            x="Weight",
            y="Term",
            color="Topic",
            facet_col="Topic",
            facet_col_wrap=3,
            orientation="h",
            title=f"Top Keywords per Discovered Topic ({self.method.upper()})",
            height=650,
        )
        fig.update_yaxes(matches=None, showticklabels=True)
        if output_html:
            fig.write_html(str(output_html))
        return fig
