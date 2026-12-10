"""Evaluation utilities for classification and topic coherence."""

from typing import Dict, Any
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


class ModelEvaluator:
    """Computes standardized evaluation metrics for NewsBot 2.0 components."""

    @staticmethod
    def evaluate_classifier(y_true, y_pred) -> Dict[str, Any]:
        acc = accuracy_score(y_true, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
        return {
            "accuracy": round(float(acc), 4),
            "macro_precision": round(float(prec), 4),
            "macro_recall": round(float(rec), 4),
            "macro_f1": round(float(f1), 4),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }

    @staticmethod
    def compute_topic_diversity(topic_words: Dict[int, list[str]]) -> float:
        """Calculate proportion of unique keywords across all discovered topics (0 to 1)."""
        all_words = [w for words in topic_words.values() for w in words]
        if not all_words:
            return 0.0
        return round(len(set(all_words)) / len(all_words), 4)
