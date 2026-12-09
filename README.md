# NewsBot Intelligence System 2.0
**Advanced NLP Integration and Analysis Platform (ITAI 2373 Final Project)**  
**Author:** Jonathan Aldana (Solo Submission)

## Project Overview
NewsBot 2.0 upgrades the midterm BBC News classification prototype into a modular, production-structured NLP intelligence platform. It integrates classical statistical NLP, supervised multi-class classification, unsupervised topic modeling (LDA & NMF), pre-trained Transformer models (DistilBART & MiniLM), multilingual detection/translation, and a state-aware conversational query interface.

## System Architecture
- **Module A — Advanced Content Analysis Engine (`src/analysis/`):** Multi-model news categorization with confidence scores (`classifier.py`), VADER polarity & narrative trajectory tracking (`sentiment_analyzer.py`), cleaned spaCy NER & sentence co-occurrence relationship mapping (`ner_extractor.py`), and LDA/NMF topic discovery & evolution (`topic_modeler.py`).
- **Module B — Language Understanding & Generation (`src/language_models/`):** Abstractive/extractive summarization (`summarizer.py`), structured executive brief generation (`generator.py`), and 384-d semantic embeddings for cosine search & query expansion (`embeddings.py`).
- **Module C — Multilingual Intelligence (`src/multilingual/`):** Automated language identification (`language_detector.py`), chunk-safe translation (`translator.py`), and cross-lingual framing/sentiment comparison (`cross_lingual_analyzer.py`).
- **Module D — Conversational Interface (`src/conversation/`):** Intent classification (`intent_classifier.py`), multi-turn query execution with context carryover (`query_processor.py`), and structured response formatting (`response_generator.py`).

## Quickstart (Google Colab & Local)
```bash
git clone [https://github.com/notjondoe/ITAI2373-NewsBot-Final.git](https://github.com/notjondoe/ITAI2373-NewsBot-Final.git)
cd ITAI2373-NewsBot-Final
pip install -r requirements.txt
python -m spacy download en_core_web_sm
pytest tests/
