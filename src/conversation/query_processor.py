"""Natural language query execution with multi-turn conversation state."""

from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
from .intent_classifier import IntentClassifier
from .response_generator import ResponseGenerator
from ..language_models.embeddings import SemanticEmbedder
from ..language_models.summarizer import ArticleSummarizer
from ..multilingual.translator import NewsTranslator


class QueryProcessor:
    """Processes natural language queries against the analyzed news corpus."""

    def __init__(
        self,
        corpus_df: pd.DataFrame,
        embedder: SemanticEmbedder | None = None,
        summarizer: ArticleSummarizer | None = None,
    ):
        self.df = corpus_df.reset_index(drop=True)
        self.intent_classifier = IntentClassifier()
        self.response_generator = ResponseGenerator()
        self.embedder = embedder or SemanticEmbedder()
        if self.embedder.corpus_embeddings is None:
            self.embedder.index_corpus(self.df)
        self.summarizer = summarizer or ArticleSummarizer()
        self.translator = NewsTranslator()
        self.history: List[Dict[str, Any]] = []
        self.last_results: pd.DataFrame = self.df.head(5)

    def process(self, user_query: str) -> str:
        """Parse intent, update conversation context, execute query, and format answer."""
        parsed = self.intent_classifier.classify(user_query)
        intent = parsed["intent"]
        filters = parsed["filters"]

        if filters["category"] is None and self.history:
            follow_up_triggers = ("those", "them", "these", "more", "same", "drill")
            if any(w in user_query.lower() for w in follow_up_triggers):
                filters["category"] = self.history[-1]["filters"].get("category")

        subset = self.df.copy()
        if filters["category"]:
            subset = subset[subset["category"].str.lower() == filters["category"]]
        if filters["sentiment"] and "emotional_tone" in subset.columns:
            subset = subset[subset["emotional_tone"].str.lower() == filters["sentiment"]]

        if intent == "sentiment_analysis":
            response = self.response_generator.format_sentiment_summary(subset, filters)

        elif intent == "topic_trends":
            response = self.response_generator.format_topic_summary(subset, filters)

        elif intent == "entity_lookup":
            response = self.response_generator.format_entity_summary(subset, user_query)

        elif intent == "summarize":
            target_text = (
                self.last_results.iloc[0]["content"]
                if not self.last_results.empty
                else subset.iloc[0]["content"]
            )
            summary = self.summarizer.summarize(target_text)
            response = self.response_generator.format_article_summary(summary)

        elif intent == "translate":
            target_lang = "es" if "spanish" in user_query.lower() else "fr"
            sample_text = self.last_results.iloc[0]["content"][:500]
            translated = self.translator.translate(sample_text, target_lang=target_lang)
            response = f"Translated Preview ({target_lang.upper()}):\n{translated}"

        elif intent == "export_report":
            export_path = Path("results/conversational_export.csv")
            export_path.parent.mkdir(parents=True, exist_ok=True)
            self.last_results.to_csv(export_path, index=False)
            response = f"Exported {len(self.last_results)} filtered articles to `{export_path}`."

        else:
            matches = self.embedder.semantic_search(
                user_query, top_k=5, category_filter=filters["category"]
            )
            if filters["sentiment"] and "emotional_tone" in matches.columns:
                filtered_matches = matches[
                    matches["emotional_tone"].str.lower() == filters["sentiment"]
                ]
                if not filtered_matches.empty:
                    matches = filtered_matches
            self.last_results = matches
            response = self.response_generator.format_search_results(matches, user_query)

        self.history.append({"query": user_query, "intent": intent, "filters": filters})
        return response
