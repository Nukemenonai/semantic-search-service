#!/usr/bin/env python3
"""Hybrid search: fuse the keyword and the semantic ranking with reciprocal rank fusion."""
from search_service.retriever import Hit, Retriever


def rrf(rankings: list[list[str]], c: int = 60,
        weights: list[float] | None = None) -> list[tuple[str, float]]:
    """Fuse rankings of doc ids (best first) into (doc_id, score) pairs, best first."""
    if c < 0:
        raise ValueError()
    if not rankings:
        return []
    scores = {}
    for ranking in rankings:
        seen = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen: 
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (c + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def fuse(hit_lists: list[list[Hit]], k: int = 10, c: int = 60,
         weights: list[float] | None = None) -> list[Hit]:
    """Fuse result lists into at most k Hit records."""
    #if len(hit_lists) <= 1: raise ValueError()
    if c < 0: raise ValueError()
    if k <= 0: raise ValueError()
    results = rrf([[hit.doc_id for hit in hits] for hits in hit_lists], c=c, weights=weights)
    return [Hit(doc_id, score, rank) for rank, (doc_id, score) in enumerate(results[:k], start=1) ]



class HybridRetriever:
    """A Retriever that fuses the results of two others."""

    def __init__(self, keyword: Retriever, semantic: Retriever, c: int = 60, depth: int = 100,
                 weights: tuple[float, float] = (1.0, 1.0)) -> None:
        """Keep the two retrievers and the fusion settings."""
        pass

    def index(self, docs: list[tuple[str, str]]) -> None:
        """Index (doc_id, text) pairs."""
        pass

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """Return at most k Hit records, best first."""
        pass
