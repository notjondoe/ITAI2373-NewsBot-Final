# NewsBot 2.0 — End-User Guide & FAQ

## How to Use NewsBot 2.0
1. **Explore & Preprocess (`notebooks/01_Data_Exploration.ipynb`):** Load the BBC News dataset, inspect category balance, and generate cleaned lemma tokens.
2. **Classify Articles (`notebooks/02_Advanced_Classification.ipynb`):** Train the classifier to automatically route incoming articles into Business, Entertainment, Politics, Sport, or Tech with confidence percentages.
3. **Discover Emerging Themes (`notebooks/03_Topic_Modeling.ipynb`):** Run LDA or NMF to uncover hidden story clusters and view interactive Plotly keyword charts.
4. **Summarize & Search (`notebooks/04_Language_Models.ipynb`):** Generate 3-sentence executive summaries with DistilBART and search the archive by meaning rather than exact keywords.
5. **Analyze Foreign-Language Coverage (`notebooks/05_Multilingual_Analysis.ipynb`):** Paste Spanish, French, or German articles to detect language, translate to English, and compare regional sentiment.
6. **Ask Questions in Plain English (`notebooks/06_Conversational_Interface.ipynb`):** Type natural queries such as `"Show me positive tech news"`, `"Summarize those"`, or `"Export report"`.

## Frequently Asked Questions (FAQ)
- **Q: Do I need paid OpenAI or cloud API keys to run NewsBot?**  
  No. All summarization, embedding, translation, and classification components run using open-source models directly in Google Colab.
- **Q: Why did accuracy improve from ~70% in the midterm to >95% in NewsBot 2.0?**  
  The midterm merged Kaggle's unlabelled test CSV with dummy sample-submission labels. `DataValidator` now trains and evaluates strictly on ground-truth labeled records.
- **Q: How do I export query results?**  
  Type `"export report"` in `QueryProcessor.process()` or call `ReportExporter.export_dataframe()` to save CSV/JSON/PDF files into `results/`.
