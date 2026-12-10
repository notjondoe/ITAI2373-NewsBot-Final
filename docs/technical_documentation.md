# NewsBot 2.0 — Technical Documentation

## 1. Architecture Overview
NewsBot 2.0 follows a layered, modular Python package design (`src/`):
1. **Ingestion & Validation Layer (`src/data_processing/data_validator.py`):** Enforces schema rules (`content`, `category`), removes nulls/duplicates, and eliminates label noise from unlabelled Kaggle test sets.
2. **Lexical & Syntactic Preprocessing (`text_preprocessor.py`, `feature_extractor.py`):** Performs regex normalization, spaCy batch lemmatization (`en_core_web_sm`), sublinear TF-IDF vectorization (`ngram_range=(1,2)`), Chi-Square feature selection, POS tagging, and dependency role counts (`nsubj`, `dobj`).
3. **Analytical Core (`src/analysis/`):** Runs Logistic Regression / Multinomial NB / Random Forest classifiers with `predict_proba` confidence intervals, VADER intra-article sentiment trajectory tracking, NER co-occurrence networks, and LDA/NMF topic modeling.
4. **Neural Language & Multilingual Layer (`src/language_models/`, `src/multilingual/`):** Uses `sshleifer/distilbart-cnn-12-6` for abstractive summarization, `all-MiniLM-L6-v2` for dense semantic search, `langdetect` for ISO language identification, and `deep-translator` for cross-lingual normalization.
5. **Conversational Interface (`src/conversation/`):** Parses user intent and filter slots (`category`, `sentiment`), maintains multi-turn context in `QueryProcessor.history`, and formats responses.

## 2. Installation Guide
1. Python 3.10+ recommended (tested on Google Colab runtimes).
2. Install dependencies: `pip install -r requirements.txt`
3. Download spaCy language model: `python -m spacy download en_core_web_sm`
4. Run verification tests: `pytest -v tests/`

## 3. Configuration Manual (`config/settings.py`)
- `RANDOM_STATE = 42` and `TEST_SIZE = 0.20` control reproducible train/test splits.
- `TFIDF_CONFIG` governs `min_df`, `max_df`, and `(1, 2)` n-gram bounds.
- `SUMMARIZER_MODEL` and `EMBEDDING_MODEL` can be swapped for any compatible Hugging Face sequence-to-sequence or sentence-embedding checkpoint.
