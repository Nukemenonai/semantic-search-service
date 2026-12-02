"""The contract every retriever of the service implements. Given: do not edit.

A retriever is indexed once with (doc_id, text) pairs and then answers
search(query, k) with at most k Hit records, best first. Scores are not
comparable between retrievers: compare ranks.
"""
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Hit:
    """One search result: the document, its score and its 1-based rank."""

    doc_id: str
    score: float
    rank: int


class Retriever(Protocol):
    """What FaissStore, BM25Index, PgVectorStore and HybridRetriever have in common."""

    def index(self, docs: list[tuple[str, str]]) -> None:
        """Index a list of (doc_id, text) pairs, replacing anything indexed before."""

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """Return a list of at most k Hit records, best first."""
