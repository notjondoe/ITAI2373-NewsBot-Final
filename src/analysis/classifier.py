"""Multi-model news classification with confidence scoring and persistence."""

from pathlib import Path
from typing import Dict, Any, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report


class NewsClassifier:
    """Trains, benchmarks, and serves multi-class news categorization models."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = {
            "Naive Bayes": MultinomialNB(),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
            "Random Forest": RandomForestClassifier(n_estimators=150, random_state=random_state),
        }
        self.best_model_name: str | None = None
        self.best_model = None

    def train_and_evaluate(
        self,
        X_train: np.ndarray,
        y_train: pd.Series,
        X_test: np.ndarray,
        y_test: pd.Series,
    ) -> Tuple[pd.DataFrame, Dict[str, str]]:
        """Train all benchmark models, select the highest-scoring model, and return metrics."""
        summary_rows = []
        reports = {}
        best_f1 = -1.0

        for name, model in self.models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            acc = accuracy_score(y_test, preds)
            macro_f1 = f1_score(y_test, preds, average="macro")

            summary_rows.append(
                {
                    "Model": name,
                    "Accuracy": round(acc, 4),
                    "Macro_F1": round(macro_f1, 4),
                }
            )
            reports[name] = classification_report(y_test, preds)

            if macro_f1 > best_f1:
                best_f1 = macro_f1
                self.best_model_name = name
                self.best_model = model

        comparison_df = pd.DataFrame(summary_rows).sort_values(
            by="Macro_F1", ascending=False
        ).reset_index(drop=True)
        return comparison_df, reports

    def predict_with_confidence(self, X: np.ndarray) -> List[Dict[str, Any]]:
        """Return primary category, confidence score, secondary category, and full probabilities."""
        if self.best_model is None:
            raise RuntimeError("No trained model available. Call train_and_evaluate() first.")

        probs = self.best_model.predict_proba(X)
        classes = self.best_model.classes_
        results = []

        for row_probs in probs:
            sorted_idx = np.argsort(row_probs)[::-1]
            primary_idx = sorted_idx[0]
            secondary_idx = sorted_idx[1]
            results.append(
                {
                    "primary_category": str(classes[primary_idx]),
                    "confidence": round(float(row_probs[primary_idx]), 4),
                    "secondary_category": str(classes[secondary_idx]),
                    "secondary_confidence": round(float(row_probs[secondary_idx]), 4),
                    "all_probabilities": {
                        str(classes[i]): round(float(row_probs[i]), 4)
                        for i in range(len(classes))
                    },
                }
            )
        return results

    def save(self, path: str | Path) -> None:
        """Persist trained classifier to disk."""
        joblib.dump(
            {"best_model_name": self.best_model_name, "best_model": self.best_model},
            path,
        )

    def load(self, path: str | Path) -> None:
        """Load trained classifier from disk."""
        payload = joblib.load(path)
        self.best_model_name = payload["best_model_name"]
        self.best_model = payload["best_model"]
