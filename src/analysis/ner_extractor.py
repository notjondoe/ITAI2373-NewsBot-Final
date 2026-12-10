"""Named Entity Recognition (NER) and Entity Relationship Mapping."""

from collections import Counter
from itertools import combinations
from typing import Dict, List, Any
import pandas as pd
import spacy


class NERExtractor:
    """Extracts named entities and maps co-occurrence relationships across documents."""

    TARGET_LABELS = {"PERSON", "ORG", "GPE", "DATE", "MONEY", "EVENT"}
    NOISE_TOKENS = {"nan", "none", "null", ""}

    def __init__(self, model_name: str = "en_core_web_sm"):
        self.nlp = spacy.load(model_name)

    def extract_entities(self, raw_text: str, max_chars: int = 2000) -> Dict[str, Any]:
        """Extract cleaned entity lists grouped by entity type."""
        doc = self.nlp(str(raw_text)[:max_chars])
        entities: Dict[str, List[str]] = {label: [] for label in self.TARGET_LABELS}

        for ent in doc.ents:
            if ent.label_ in self.TARGET_LABELS:
                cleaned_ent = ent.text.strip()
                if cleaned_ent.lower() not in self.NOISE_TOKENS and len(cleaned_ent) > 1:
                    entities[ent.label_].append(cleaned_ent)

        result: Dict[str, Any] = dict(entities)
        result["total_entities"] = sum(len(v) for v in entities.values())
        return result

    def extract_batch(self, texts: pd.Series | List[str]) -> pd.DataFrame:
        """Extract named entities for a batch of articles."""
        return pd.DataFrame([self.extract_entities(t) for t in texts])

    def build_entity_relationships(
        self, texts: pd.Series | List[str], top_k: int = 25
    ) -> List[Dict[str, Any]]:
        """Map sentence-level co-occurrences between PERSON, ORG, GPE, and EVENT entities."""
        rel_labels = {"PERSON", "ORG", "GPE", "EVENT"}
        pair_counter: Counter = Counter()

        for text in texts:
            doc = self.nlp(str(text)[:2000])
            for sent in doc.sents:
                sent_ents = sorted(
                    {
                        (ent.text.strip(), ent.label_)
                        for ent in sent.ents
                        if ent.label_ in rel_labels
                        and ent.text.strip().lower() not in self.NOISE_TOKENS
                        and len(ent.text.strip()) > 1
                    }
                )
                for (ent_a, type_a), (ent_b, type_b) in combinations(sent_ents, 2):
                    if ent_a.lower() != ent_b.lower():
                        pair_counter[((ent_a, type_a), (ent_b, type_b))] += 1

        relationships = []
        for ((ent_a, type_a), (ent_b, type_b)), weight in pair_counter.most_common(top_k):
            relationships.append(
                {
                    "source": ent_a,
                    "source_type": type_a,
                    "target": ent_b,
                    "target_type": type_b,
                    "co_occurrences": weight,
                }
            )
        return relationships
