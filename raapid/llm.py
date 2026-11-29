"""Thin wrapper over the Gemini client: one place for the client, embeddings,
and token accounting (for the cost and latency notes)."""
import time
from dataclasses import dataclass, field

import numpy as np
from google import genai
from google.genai import types

from .config import EMBED_MODEL, GEMINI_API_KEY

client = genai.Client(api_key=GEMINI_API_KEY)


@dataclass
class Usage:
    """Tokens and calls for one request, per model, so cost can be reported."""

    calls: dict = field(default_factory=dict)

    def add(self, model: str, response) -> None:
        meta = getattr(response, "usage_metadata", None)
        row = self.calls.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        row["calls"] += 1
        if meta:
            row["input_tokens"] += meta.prompt_token_count or 0
            row["output_tokens"] += (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)


def generate(model: str, contents, config: types.GenerateContentConfig, usage: Usage | None = None, attempts: int = 3):
    """generate_content with retries on rate limits and temporary server errors only.
    Other errors (a bad request) are raised at once: retrying cannot fix them."""
    for attempt in range(1, attempts + 1):
        try:
            r = client.models.generate_content(model=model, contents=contents, config=config)
            if usage:
                usage.add(model, r)
            return r
        except genai.errors.APIError as e:
            if e.code not in (429, 500, 503) or attempt == attempts:
                raise
            time.sleep(2 ** attempt)


def embed(texts: list[str], task_type: str) -> np.ndarray:
    """Unit-normalised embeddings, so cosine similarity is a dot product.
    task_type is RETRIEVAL_DOCUMENT for chunks and RETRIEVAL_QUERY for questions."""
    vectors = []
    for i in range(0, len(texts), 100):
        r = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[i : i + 100],
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in r.embeddings)
    m = np.array(vectors, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)
