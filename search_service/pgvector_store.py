#!/usr/bin/env python3
"""Semantic search with the vectors in PostgreSQL (pgvector), behind the Retriever interface."""
from typing import Any, Callable, Protocol, Sequence

from search_service.retriever import Hit

known_metrics = {
    "l2": "<->",
    "cosine": "<=>",
    "ip": "<#>"
}

class Cursor(Protocol):
    """The part of a database cursor (psycopg) this module uses."""

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> Any: ...

    def fetchall(self) -> list[tuple]: ...


class Connection(Protocol):
    """The part of a database connection (psycopg) this module uses."""

    def cursor(self) -> Cursor: ...

    def commit(self) -> None: ...


def schema_sql(dim: int) -> list[str]:
    """Return [enable the vector extension, create table documents(doc_id, content, embedding vector(dim))]."""
    if dim < 1:
        raise ValueError
    return [ 
        "CREATE EXTENSION IF NOT EXISTS vector", 
        f"CREATE TABLE documents(doc_id text PRIMARY KEY, content text NOT NULL, embedding vector({dim}) NOT NULL)"
    ]


def vector_literal(values: Sequence[float]) -> str:
    """Return the text pgvector reads as a vector, e.g. '[1.0,0.5]'. ValueError if values is empty."""
    if len(values) == 0: 
        raise ValueError
    str_floats = map(lambda x: str(float(x)), values)
    return  "[" + ",".join(str_floats) + "]"
    
def insert_row(cursor: Cursor, doc_id: str, content: str, embedding: Sequence[float]) -> None:
    """Insert one document with a single cursor.execute call; the values go in as parameters."""
    cursor.execute(
        "INSERT INTO documents (doc_id, content, embedding) VALUES (%s, %s, %s::vector)",
        (doc_id, content, vector_literal(embedding))
    )
    

def nearest_sql(metric: str) -> str:
    """Return the SELECT that gives (doc_id, distance) closest first, using the operator of metric."""
    if metric not in known_metrics.keys():
        raise ValueError("unknown metric: " + metric)
    return f"SELECT doc_id, embedding {known_metrics[metric]} %s::vector AS distance FROM documents ORDER BY distance LIMIT %s"

def measure(metric: str, distance: float) -> float:
    """Turn the operator's distance into the metric's own number, rounded to 4 places."""
    if metric not in known_metrics.keys():
        raise ValueError("unknown metric: " + metric)
    if metric == "cosine":
        x = 1 - distance 
        return round(x, 4)
    elif metric == "ip":
        return round(-distance, 4)
    elif metric == "l2":
        return round(distance, 4)


def nearest(cursor: Cursor, query: Sequence[float], k: int = 3,
            metric: str = "cosine") -> list[tuple[str, float]]:
    """Return the k closest (doc_id, measure(metric, distance)) pairs, closest first. ValueError if k < 1."""
    if k < 1: 
        raise ValueError()
    if metric not in known_metrics.keys():
        raise ValueError("unknown metric: "+ metric)
    stmt = nearest_sql(metric)
    cursor.execute(stmt, (vector_literal(query), k))
    return [(doc_id, measure(metric, distance)) for doc_id, distance in cursor.fetchall()]


class PgVectorStore:
    """A semantic Retriever that keeps the embeddings in a PostgreSQL table."""

    def __init__(self, connection: Connection, encode: Callable[[list[str]], Sequence[Sequence[float]]],
                 dim: int, metric: str = "cosine") -> None:
        """Keep the connection, the text encoder and the vector size (ValueError for an unknown metric)."""
        nearest_sql(metric)
        self._connection = connection
        self._encode = encode
        self._dim = dim
        self._metric = metric

    def index(self, docs: list[tuple[str, str]]) -> None:
        """Recreate table documents and store every (doc_id, text) pair with its embedding."""
        stmts = schema_sql(self._dim)
        cursor = self._connection.cursor()
        cursor.execute("DROP TABLE IF EXISTS documents")
        cursor.execute(stmts[0])
        cursor.execute(stmts[1])

        if  docs:
            vectors = self._encode([doc[1] for doc in docs])
            for (doc_id, text), vector in zip(docs, vectors):
                insert_row(cursor, doc_id, text, vector)
        self._connection.commit()

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """Return at most k Hit records, closest first, ranks from 1. ValueError if k < 1."""
        if k < 1:
            raise ValueError()
        vector = self._encode([query])[0]
        cursor = self._connection.cursor()
        rows = nearest(cursor, vector, k, self._metric)
        if not rows: return []
        return [Hit(doc_id, float(score), rank) for rank, (doc_id, score) in enumerate(rows, start=1)]


def index_sql(metric: str, m: int = 16, ef_construction: int = 64) -> str:
    """Return CREATE INDEX ... USING hnsw for metric. 
    ValueError for an unknown metric or out-of-range m/ef_construction.
    """
    if metric not in known_metrics.keys():
        raise ValueError("unknown metric: " + metric)
    if  not  2 <= m <= 100 or not 4<= ef_construction <= 1000 or ef_construction < 2 * m:
        raise ValueError()
    return f"CREATE INDEX ON documents USING hnsw (embedding vector_{metric}_ops) WITH (m = {m}, ef_construction = {ef_construction})"
