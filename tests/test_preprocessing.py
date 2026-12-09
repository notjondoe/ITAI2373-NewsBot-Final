"""Unit tests for DataValidator and TextPreprocessor."""

import pandas as pd
from src.data_processing.data_validator import DataValidator
from src.data_processing.text_preprocessor import TextPreprocessor


def test_clean_and_normalize():
    tp = TextPreprocessor()
    raw = "BREAKING: Visit https://example.com! Apple's stock rose <b>10%</b> today."
    cleaned = tp.clean_and_normalize(raw)
    assert "http" not in cleaned
    assert "<b>" not in cleaned
    assert "apple" in cleaned


def test_preprocess_text_lemmatizes():
    tp = TextPreprocessor()
    result = tp.preprocess_text("The companies were running faster models yesterday.")
    assert "company" in result
    assert "run" in result


def test_data_validator_removes_duplicates_and_short_rows():
    validator = DataValidator(min_text_length=20)
    df = pd.DataFrame(
        {
            "content": [
                "Valid long business news article about global markets.",
                "Valid long business news article about global markets.",
                "Too short",
                None,
            ],
            "category": ["business", "business", "tech", "sport"],
        }
    )
    clean_df = validator.validate_and_clean(df)
    assert len(clean_df) == 1
    assert clean_df.iloc[0]["category"] == "business"

