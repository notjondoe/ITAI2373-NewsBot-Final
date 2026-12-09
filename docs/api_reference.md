# NewsBot 2.0 — API Reference

## `src.data_processing`
- **`DataValidator(min_text_length=30)`**
  - `load_bbc_dataset(train_csv_path) -> pd.DataFrame`: Loads and validates labeled BBC News CSV data.
  - `validate_and_clean(df) -> pd.DataFrame`: Drops nulls, short texts, and duplicates.
  - `get_quality_report(df) -> dict`: Returns row counts, null stats, and length metrics.
- **`TextPreprocessor(model_name="en_core_web_sm")`**
  - `clean_and_normalize(text) -> str`: Lowercases and strips URLs, HTML, and punctuation.
  - `preprocess_text(raw_text) -> str`: Cleans and lemmatizes a single string.
  - `preprocess_batch(texts, batch_size=64) -> list[str]`: Batch lemmatization via `nlp.pipe`.
- **`FeatureExtractor(tfidf_params=None, spacy_model="en_core_web_sm")`**
  - `fit_transform_tfidf(processed_texts) -> np.ndarray`: Fits TF-IDF and returns feature matrix.
  - `get_top_chi2_terms(features, labels, top_n=10) -> dict`: Top Chi-Square n-grams per class.
  - `extract_linguistic_features(texts, max_chars=1000) -> pd.DataFrame`: POS & dependency counts.

## `src.analysis`
- **`NewsClassifier(random_state=42)`**
  - `train_and_evaluate(X_train, y_train, X_test, y_test) -> tuple[pd.DataFrame, dict]`: Benchmarks NB, LR, and RF models.
  - `predict_with_confidence(X) -> list[dict]`: Returns primary/secondary categories and probabilities.
- **`SentimentAnalyzer()`**
  - `analyze_text(text) -> dict`: Returns compound, pos, neu, neg scores and tone label.
  - `track_sentiment_evolution(text, n_segments=3) -> dict`: Computes narrative trajectory and shift.
- **`NERExtractor(model_name="en_core_web_sm")`**
  - `extract_entities(raw_text, max_chars=2000) -> dict`: Extracts cleaned `PERSON`, `ORG`, `GPE`, `DATE`, `MONEY`, `EVENT`.
  - `build_entity_relationships(texts, top_k=25) -> list[dict]`: Sentence co-occurrence edges.
- **`TopicModeler(n_topics=5, method="lda", random_state=42)`**
  - `fit_transform(documents) -> np.ndarray`: Fits LDA or NMF topic model.
  - `get_topic_words(topic_id, n_words=10) -> list[str]`: Top keywords for a topic.
  - `assign_clusters(documents=None) -> pd.DataFrame`: Dominant topic ID and confidence per article.
  - `track_topic_evolution(timestamps=None, n_periods=5) -> pd.DataFrame`: Topic prevalence across periods.
  - `visualize_topics(output_html=None) -> plotly.Figure`: Interactive horizontal bar visualization.

## `src.language_models`, `src.multilingual`, `src.conversation`
- **`ArticleSummarizer.summarize(text, max_length=120, min_length=35, use_abstractive=True) -> str`**
- **`SemanticEmbedder.semantic_search(query, top_k=5, category_filter=None) -> pd.DataFrame`**
- **`CrossLingualAnalyzer.compare_coverage(articles) -> pd.DataFrame`**
- **`QueryProcessor(corpus_df).process(user_query) -> str`**
