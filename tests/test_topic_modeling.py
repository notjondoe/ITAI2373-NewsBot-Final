"""Unit tests for TopicModeler (LDA and NMF)."""

from src.analysis.topic_modeler import TopicModeler


def test_lda_and_nmf_fit_transform():
    docs = [
        "market bank economy growth investor stock trade",
        "film actor award cinema music director star",
        "election minister government parliament policy vote",
        "match goal player coach league trophy team",
        "software user computer technology security digital",
    ] * 4

    for method in ["lda", "nmf"]:
        tm = TopicModeler(n_topics=3, method=method, random_state=42)
        tm.vectorizer.set_params(min_df=1)
        matrix = tm.fit_transform(docs)
        assert matrix.shape == (len(docs), 3)
        words = tm.get_topic_words(0, n_words=5)
        assert len(words) == 5
        clusters = tm.assign_clusters()
        assert len(clusters) == len(docs)
        
