"""Decision 5: the icd10_lookup tool. It searches the code table with the same
hybrid method as document retrieval (embeddings + BM25, merged by RRF) and returns
a few candidates. The pipeline records every code it returns, so a code the model
types from memory can be caught afterwards."""
import json

import numpy as np
from rank_bm25 import BM25Okapi

from .config import ICD10_PATH
from .index import tokenize
from .llm import embed
from .retrieve import rrf_merge


class ICD10Lookup:
    def __init__(self) -> None:
        self.codes = json.loads(ICD10_PATH.read_text())["codes"]
        self.by_code = {c["code"]: c for c in self.codes}
        texts = [f'{c["code"]} {c["description"]}' for c in self.codes]
        self.vectors = embed(texts, "RETRIEVAL_DOCUMENT")
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def __call__(self, conditions: list[str], top_k: int = 4) -> dict[str, list[dict]]:
        """Look up several conditions at once: one embedding call for all of them,
        so a batch costs one round trip instead of one per condition."""
        queries = embed(conditions, "RETRIEVAL_QUERY")
        out = {}
        for condition, q in zip(conditions, queries):
            by_meaning = list(np.argsort(-(self.vectors @ q)))
            by_keyword = list(np.argsort(-self.bm25.get_scores(tokenize(condition))))
            fused = rrf_merge(by_meaning, by_keyword)
            best = sorted(fused, key=fused.get, reverse=True)[:top_k]
            out[condition] = [self.codes[i] for i in best]
        return out


# What the model sees: the tool's name, purpose and argument.
DECLARATION = {
    "name": "icd10_lookup",
    "description": (
        "Search the ICD-10-CM code table for documented conditions, symptoms or history "
        "and return candidate codes with their official descriptions, per condition. "
        "Look up every condition you need in one call. Every code you suggest or "
        "mention must come from a result of this tool."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "conditions": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Each condition once, as documented, e.g. ['type 2 diabetes with chronic kidney disease', 'chronic kidney disease stage 3b'].",
            }
        },
        "required": ["conditions"],
    },
}
