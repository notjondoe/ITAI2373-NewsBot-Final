"""Configuration management for NewsBot Intelligence System 2.0."""

from pathlib import Path

# Base directory paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
DOCS_DIR = BASE_DIR / "docs"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure required directories exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR, DOCS_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Dataset & Preprocessing Settings
RANDOM_STATE = 42
TEST_SIZE = 0.20
MAX_SAMPLE_ROWS = 2000
SPACY_MODEL = "en_core_web_sm"

# TF-IDF Settings (carried over and tuned from Midterm)
TFIDF_CONFIG = {
    "sublinear_tf": True,
    "min_df": 5,
    "max_df": 0.90,
    "norm": "l2",
    "ngram_range": (1, 2),
    "stop_words": "english",
}

# Topic Modeling Settings
DEFAULT_N_TOPICS = 5
TOP_WORDS_PER_TOPIC = 10

# Pretrained Model Identifiers (Colab-friendly lightweight models)
SUMMARIZER_MODEL = "sshleifer/distilbart-cnn-12-6"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Categories in BBC News Dataset
NEWS_CATEGORIES = ["business", "entertainment", "politics", "sport", "tech"]
