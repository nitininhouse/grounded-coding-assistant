"""Decision 2: hybrid search. Embedding similarity and BM25 each rank every chunk;
Reciprocal Rank Fusion merges the two rankings, so a chunk ranked high by both wins.

Patient notes and rule documents (coding guidelines, payer policies) are searched
separately, each with its own top-k. In one shared top-k, a patient's own note
sections crowded out the guideline needed to code them (eval Q4)."""
from dataclasses import dataclass

import numpy as np

from .config import RRF_K, TOP_K_NOTES, TOP_K_RULES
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


def is_rule(chunk) -> bool:
    """Rule documents are the P-files: coding guidelines and payer policies."""
    return chunk.doc_id.startswith("P")


def _rank(index: Index, query: str) -> tuple[list[int], dict[int, float], np.ndarray]:
    """Hybrid ranking of every chunk for one query: (positions best first, RRF scores, cosine similarities)."""
    q = embed([query], "RETRIEVAL_QUERY")[0]
    similarity = index.vectors @ q
    by_meaning = list(np.argsort(-similarity))
    by_keyword = list(np.argsort(-index.bm25.get_scores(tokenize(query))))
    fused = rrf_merge(by_meaning, by_keyword)
    return sorted(fused, key=fused.get, reverse=True), fused, similarity


def search(index: Index, question: str, top_notes: int = TOP_K_NOTES, top_rules: int = TOP_K_RULES) -> list[Hit]:
    """Two steps, the way a coder works: find the patient's notes for the question,
    then find the rules using the question plus what those notes say. Which rule
    applies depends on the note ("rule out COPD"), not on the question ("can COPD
    be coded?"), so the rules cannot be found from the question alone (eval Q4).

    Each hit's similarity is to the question itself, so the "nothing relevant"
    threshold is never loosened by the note text added in step 2."""
    ranked, fused, similarity = _rank(index, question)
    notes = [i for i in ranked if not is_rule(index.chunks[i])][:top_notes]

    note_text = "\n".join(index.chunks[i].text for i in notes[:3])
    rule_ranked, rule_fused, _ = _rank(index, f"{question}\n{note_text}")
    rules = [i for i in rule_ranked if is_rule(index.chunks[i])][:top_rules]

    return [Hit(index.chunks[i].chunk_id, fused[i], float(similarity[i])) for i in notes] + [
        Hit(index.chunks[i].chunk_id, rule_fused[i], float(similarity[i])) for i in rules
    ]
