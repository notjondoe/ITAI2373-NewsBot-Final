"""End-to-end integration test across NewsBot 2.0 modules."""

import pandas as pd
from src.analysis.sentiment_analyzer import SentimentAnalyzer
from src.analysis.ner_extractor import NERExtractor
from src.conversation.query_processor import QueryProcessor


def test_end_to_end_query_pipeline():
    df = pd.DataFrame(
        {
            "content": [
                "Microsoft launched a breakthrough AI cloud platform in London with strong investor optimism.",
                "Arsenal won the championship match after a dramatic late goal.",
            ],
            "category": ["tech", "sport"],
        }
    )

    sa = SentimentAnalyzer()
    ner = NERExtractor()

    sent_df = sa.analyze_batch(df["content"])
    ner_df = ner.extract_batch(df["content"])
    enriched_df = pd.concat([df, sent_df, ner_df], axis=1)

    qp = QueryProcessor(enriched_df)
    search_reply = qp.process("Show me positive tech news")
    assert "TECH" in search_reply

    sentiment_reply = qp.process("What is the sentiment breakdown for tech?")
    assert "Sentiment Breakdown" in sentiment_reply

