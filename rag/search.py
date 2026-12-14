"""Search over the chunks: by meaning (vectors), by words (BM25), and the two combined."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

from rag.chunking import Chunk
from rag.embed import Embedder


def tokenize(text: str) -> list[str]:
    # Keeps codes like "of-450h" and "e-26" as single tokens.
    return re.findall(r"[\w\-]+", text.lower())


class Index:
    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        self.chunks = chunks
        self.embedder = embedder
        self.vectors = embedder.embed([c.text for c in chunks], "passage")
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def vector_search(self, query: str, k: int = 50) -> list[int]:
        """Indexes of the k chunks closest in meaning to the query, best first."""
        q = self.embedder.embed([query], "query")[0]
        scores = self.vectors @ q
        return [int(i) for i in np.argsort(-scores)[:k]]

    def bm25_search(self, query: str, k: int = 50) -> list[int]:
        """Indexes of the k chunks with the best word match, best first."""
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(-scores)[:k] if scores[i] > 0]


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: every list adds 1 / (k + rank) to the chunk's score (rank starts at 1)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            scores[i] = scores.get(i, 0.0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def is_current(chunk: Chunk) -> bool:
    """False for chunks from documents marked "status: superseded" (replaced by a newer version)."""
    return chunk.meta.get("status") != "superseded"


def _comparison_evidence(index: Index, query: str) -> list[int]:
    """Return one range-evidence chunk per electric model for comparison questions."""
    normalized = query.lower()
    compares = any(word in normalized for word in ("יותר", "ובכמה", "לעומת", "השווה"))
    asks_range = "טווח" in normalized or "נסיעה" in normalized
    asks_electric = "חשמלי" in normalized or "חשמלית" in normalized
    if not (compares and asks_range and asks_electric):
        return []

    model_ids = sorted({
        str(chunk.meta["model"])
        for chunk in index.chunks
        if chunk.meta.get("type") == "model"
        and chunk.meta.get("model")
        and "חשמלי" in chunk.text
        and is_current(chunk)
    })

    evidence = []
    for model_id in model_ids:
        matches = [
            i for i, chunk in enumerate(index.chunks)
            if chunk.meta.get("model") == model_id and "טווח נסיעה" in chunk.text
        ]
        if matches:
            evidence.append(matches[0])
    return evidence


def search(index: Index, query: str, mode: str = "vector", top_k: int = 5,
           current_only: bool = False) -> list[Chunk]:
    if mode == "vector":
        ranked = index.vector_search(query)
    elif mode == "hybrid":
        ranked = rrf([index.vector_search(query), index.bm25_search(query)])
    else:
        raise ValueError(f"unknown mode: {mode}")
    if current_only:
        ranked = [i for i in ranked if is_current(index.chunks[i])]
        # A comparative answer needs evidence for every model, not just the
        # single document that happens to rank highest for the whole question.
        if mode == "hybrid":
            evidence = _comparison_evidence(index, query)
            ranked = evidence + [i for i in ranked if i not in evidence]
    return [index.chunks[i] for i in ranked[:top_k]]
