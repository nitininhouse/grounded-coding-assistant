"""Build the search index once: chunk every document, add an LLM-written context
line to each chunk (Anthropic's contextual retrieval), embed, and save to disk.

The context line only helps search find the chunk. Evidence, citations and the
judge's support check always use the chunk's original text.
"""
import json
import re
from dataclasses import asdict

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk, chunk_document
from .config import CHEAP_MODEL, DOCS_DIR, INDEX_DIR
from .llm import client, embed

CONTEXT_PROMPT = """<document>
{document}
</document>

Here is one chunk from the document above:
<chunk>
{chunk}
</chunk>

Write one or two sentences that situate this chunk within the document, to improve
search retrieval of the chunk: whose record or which policy it belongs to, and what
the section is about. Use only information in the document. Do not add clinical facts,
codes or conclusions that the document does not state. Answer with the sentences only."""


def tokenize(text: str) -> list[str]:
    """Lowercase words, keeping codes like e11.22 and numbers like 3b whole."""
    return re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)?", text.lower())


def build() -> None:
    INDEX_DIR.mkdir(exist_ok=True)
    chunks: list[Chunk] = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        document = path.read_text()
        for chunk in chunk_document(path):
            r = client.models.generate_content(
                model=CHEAP_MODEL,
                contents=CONTEXT_PROMPT.format(document=document, chunk=chunk.text),
            )
            chunk.context = (r.text or "").strip()
            chunks.append(chunk)
        print(f"  {path.stem}: chunks done")
    vectors = embed([c.search_text() for c in chunks], "RETRIEVAL_DOCUMENT")
    (INDEX_DIR / "chunks.json").write_text(json.dumps([asdict(c) for c in chunks], indent=1))
    np.save(INDEX_DIR / "vectors.npy", vectors)
    print(f"index built: {len(chunks)} chunks")


class Index:
    """The saved index, loaded into memory: chunks, their vectors and a BM25 index."""

    def __init__(self) -> None:
        rows = json.loads((INDEX_DIR / "chunks.json").read_text())
        self.chunks = []
        for row in rows:
            row.pop("label", None)
            self.chunks.append(Chunk(**row))
        self.by_id = {c.chunk_id: c for c in self.chunks}
        self.vectors = np.load(INDEX_DIR / "vectors.npy")
        self.bm25 = BM25Okapi([tokenize(c.search_text()) for c in self.chunks])
