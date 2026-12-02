#!/usr/bin/env python3
"""BM25 keyword search: the baseline every semantic search is measured against."""
import math
import re
from collections import Counter

from search_service.retriever import Hit

STOPWORDS = frozenset({"a", "an", "and", "are", "as", "at", "be", "by", "for",
                       "in", "is", "it", "of", "on", "or", "the", "to", "with"})


def tokenize(text: str) -> list[str]:
    """Split text into lowercase a-z0-9 words, 
    dropping STOPWORDS. Any other character ends a word."""
    if not text: return []
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [token for token in tokens if token not in STOPWORDS]


def doc_frequencies(tokenized_docs: list[list[str]]) -> dict[str, int]:
    """Return {word: number of documents containing it}; 
    a repeat in one document counts once."""
    frequencies = Counter()
    for doc in tokenized_docs:
        frequencies.update(set(doc))
    return frequencies


def idf(n_docs: int, doc_freq: int) -> float:
    """Return log(1 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5)). 
    ValueError if doc_freq is outside 0..n_docs."""
    if doc_freq > n_docs or doc_freq < 0: 
        raise ValueError("doc_freq is outside 0..n_docs")
    return math.log(1 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))


def term_score(tf: int, doc_len: int, avg_len: float, idf_value: float,
               k1: float = 1.5, b: float = 0.75) -> float:
    """Return idf_value * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_len))."""
    return idf_value * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_len))


class BM25Index:
    """A keyword Retriever ranked by BM25."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        """Store k1 and b (ValueError unless k1 >= 0 and 0 <= b <= 1)."""
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError
        self.k1 = k1
        self.b = b 
        self._docs = []
        self._ids = []
        self._counts = {}
        self._lengths = {}
        self._doc_frequencies = None

    def index(self, docs: list[tuple[str, str]]) -> None:
        """Index (doc_id, text) pairs, replacing anything indexed before."""
        tokens = []
        self._ids, self._counts, self._lengths, self._doc_frequencies = [], {}, {}, None 
        for doc_id, text in docs: 
            doc_tokens = tokenize(text)
            tokens.append(doc_tokens)
            self._ids.append(doc_id)
            self._counts[doc_id] = Counter(doc_tokens)
            self._lengths[doc_id] = len(doc_tokens)
        self._doc_frequencies = doc_frequencies(tokens)
        self._avg_len = sum(self._lengths.values()) / len(self._lengths) if self._lengths else 0
             

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """Return the k best Hit(doc_id, score, rank) for a query, best first; ValueError if k < 1."""
        if k < 1: 
            raise ValueError
        tokens = set(tokenize(query))
        if not tokens:
            return []
        scores = {}
        for doc_id in self._ids: 
            score = 0
            for term in tokens:
                tf = self._counts[doc_id][term]
                if tf == 0: continue 
                _idf = idf(len(self._ids), self._doc_frequencies[term])
                score += term_score(
                    tf=tf,
                    doc_len=self._lengths[doc_id],
                    avg_len=self._avg_len,
                    idf_value=_idf,
                    k1=self.k1,
                    b=self.b
                )
            if score > 0:
                scores[doc_id] = score
        
        ordered_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [Hit(doc_id, score, rank) for rank, (doc_id, score) in enumerate(ordered_scores[:k], start=1)]

    def explain(self, query: str, doc_id: str) -> dict[str, float]:
        """Return {word: term_score} for the query words in a document; KeyError(doc_id) if not indexed."""
        if doc_id not in self._counts:
            raise KeyError(doc_id)
        tokenized_query = set(tokenize(query))
        scores = {}
        for word in tokenized_query:
            tf = self._counts[doc_id][word]
            if tf == 0: continue
            _idf = idf(len(self._ids), self._doc_frequencies[word])
            scores[word] = term_score(
                tf=tf,
                doc_len=self._lengths[doc_id],
                avg_len=self._avg_len,
                idf_value=_idf,
                k1=self.k1,
                b=self.b
            )
        return scores

