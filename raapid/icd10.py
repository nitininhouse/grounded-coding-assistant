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

    def __call__(self, condition: str, top_k: int = 4) -> list[dict]:
        q = embed([condition], "RETRIEVAL_QUERY")[0]
        by_meaning = list(np.argsort(-(self.vectors @ q)))
        by_keyword = list(np.argsort(-self.bm25.get_scores(tokenize(condition))))
        fused = rrf_merge(by_meaning, by_keyword)
        best = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [self.codes[i] for i in best]


# What the model sees: the tool's name, purpose and argument.
DECLARATION = {
    "name": "icd10_lookup",
    "description": (
        "Search the ICD-10-CM code table for a documented condition, symptom or history "
        "and return candidate codes with their official descriptions. Every code you "
        "suggest or mention must come from a result of this tool."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "condition": {
                "type": "string",
                "description": "The condition as documented, e.g. 'type 2 diabetes with chronic kidney disease stage 3b'.",
            }
        },
        "required": ["condition"],
    },
}
