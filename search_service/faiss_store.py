"""A flat FAISS index behind the Retriever interface. Given: do not edit.

FaissStore embeds the documents with embedder.encode and searches them with
an exact inner-product index (IndexFlatIP), which is the cosine similarity on
unit vectors. FAISS ids are positions in the order the vectors were added, so
the store keeps the list that maps a position to a doc_id. FAISS pads missing
results with the id -1 when k is larger than the number of vectors; search
drops those, so it may return fewer than k hits.
"""
import faiss

from search_service import embedder
from search_service.retriever import Hit


class FaissStore:
    """Exact semantic search over an in-memory index."""

    def __init__(self):
        self._ids = []
        self._index = None

    def index(self, docs):
        """Embed (doc_id, text) pairs and replace the index."""
        self._ids = [doc_id for doc_id, _ in docs]
        self._index = faiss.IndexFlatIP(embedder.DIMENSIONS)
        if docs:
            self._index.add(embedder.encode([text for _, text in docs]))

    def search(self, query, k=10):
        """Return at most k Hit records, best first."""
        if k < 1:
            raise ValueError("k must be 1 or more")
        if self._index is None or not self._ids:
            return []
        scores, positions = self._index.search(embedder.encode([query]), k)
        hits = []
        for score, position in zip(scores[0], positions[0]):
            if position == -1:
                continue
            hits.append(Hit(self._ids[position], float(score), len(hits) + 1))
        return hits
