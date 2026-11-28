#!/usr/bin/env python3
"""BM25 keyword search: the baseline every semantic search is measured against."""
import math
import re
from collections import Counter

from search_service.retriever import Hit

STOPWORDS = frozenset({"a", "an", "and", "are", "as", "at", "be", "by", "for",
                       "in", "is", "it", "of", "on", "or", "the", "to", "with"})


def tokenize(text):
    """Split text into lowercase a-z0-9 words, 
    dropping STOPWORDS. Any other character ends a word."""
    if not text: return []
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [token for token in tokens if token not in STOPWORDS]


def doc_frequencies(tokenized_docs):
    """Return {word: number of documents containing it}; 
    a repeat in one document counts once."""
    tokenized_docs_u = [set(doc) for doc in tokenized_docs]
    frequencies = {}
    for doc in tokenized_docs_u:
        for word in doc:
            if not frequencies.get(word):
                frequencies[word] = 1
            else: 
                frequencies[word] += 1
    return frequencies


def idf(n_docs, doc_freq):
    """Return log(1 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5)). 
    ValueError if doc_freq is outside 0..n_docs."""
    if doc_freq > n_docs or doc_freq < 0: 
        raise ValueError("doc_freq is outside 0..n_docs")
    return math.log(1 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))



def term_score(tf, doc_len, avg_len, idf_value, k1=1.5, b=0.75):
    """Return idf_value * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_len))."""
    pass


class BM25Index:
    """A keyword Retriever ranked by BM25."""

    def __init__(self, k1=1.5, b=0.75):
        """Store k1 and b (ValueError unless k1 >= 0 and 0 <= b <= 1)."""
        self.k1 = k1
        self.b = b
        self._docs = []

    def index(self, docs):
        """Index (doc_id, text) pairs, replacing anything indexed before."""
        pass

    def search(self, query, k=10):
        """Return the k best Hit(doc_id, score, rank) for a query, best first; ValueError if k < 1."""
        pass

    def explain(self, query, doc_id):
        """Return {word: term_score} for the query words in a document; KeyError(doc_id) if not indexed."""
        pass
