"""Decision 2: hybrid search. Embedding similarity and BM25 each rank every chunk;
Reciprocal Rank Fusion merges the two rankings, so a chunk ranked high by both wins."""
from dataclasses import dataclass

import numpy as np

from .config import RRF_K, TOP_K
from .index import Index, tokenize
from .llm import embed


@dataclass
class Hit:
    chunk_id: str
    rrf: float
    similarity: float  # cosine similarity of the question to this chunk


def rrf_merge(*rankings: list[int], k: int = RRF_K) -> dict[int, float]:
    """Each ranking is a list of item positions, best first; score = sum of 1/(k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def search(index: Index, question: str, top_k: int = TOP_K) -> list[Hit]:
    q = embed([question], "RETRIEVAL_QUERY")[0]
    similarity = index.vectors @ q
    by_meaning = list(np.argsort(-similarity))
    by_keyword = list(np.argsort(-index.bm25.get_scores(tokenize(question))))
    fused = rrf_merge(by_meaning, by_keyword)
    best = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [Hit(index.chunks[i].chunk_id, fused[i], float(similarity[i])) for i in best]
