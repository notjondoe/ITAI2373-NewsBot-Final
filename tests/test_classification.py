"""Unit tests for FeatureExtractor and NewsClassifier."""

import pandas as pd
from src.data_processing.feature_extractor import FeatureExtractor
from src.analysis.classifier import NewsClassifier


def test_classifier_train_and_predict():
    texts = [
        "stock market bank profit economy shares growth",
        "company revenue merger investor dividend trade",
        "football match goal coach stadium tournament",
        "tennis player championship medal league score",
        "software computer cyber network internet chip",
        "artificial intelligence data algorithm mobile app",
    ] * 4
    labels = pd.Series(["business", "business", "sport", "sport", "tech", "tech"] * 4)

    fe = FeatureExtractor(tfidf_params={"min_df": 1})
    X = fe.fit_transform_tfidf(texts)

    clf = NewsClassifier(random_state=42)
    comparison_df, _ = clf.train_and_evaluate(X[:18], labels[:18], X[18:], labels[18:])
    assert not comparison_df.empty

    preds = clf.predict_with_confidence(X[:2])
    assert len(preds) == 2
    assert "primary_category" in preds[0]
    assert 0.0 <= preds[0]["confidence"] <= 1.0

