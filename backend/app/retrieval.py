"""Vector stores and hybrid fusion.

Two interchangeable stores implement the same interface:
- InMemoryStore: numpy cosine similarity + BM25. Zero setup; used for local dev, tests and evals.
- PgVectorStore: Postgres with pgvector (HNSW index) + built-in full-text search (GIN index).
"""

import math
import re
import threading
from collections import Counter, defaultdict
from typing import Literal, Protocol

import numpy as np

from .models import Chunk, Document, ScoredChunk
from .text import tokenize

RetrievalMode = Literal["hybrid", "vector", "keyword"]


class VectorStore(Protocol):
    def add_document(self, doc: Document, chunks: list[Chunk]) -> None: ...
    def list_documents(self) -> list[Document]: ...
    def delete_document(self, doc_id: str) -> bool: ...
    def vector_search(self, embedding: list[float], k: int) -> list[ScoredChunk]: ...
    def keyword_search(self, query: str, k: int) -> list[ScoredChunk]: ...


def reciprocal_rank_fusion(result_lists: list[list[ScoredChunk]], k: int = 60) -> list[ScoredChunk]:
    """Merge ranked lists with RRF: score(d) = sum(1 / (k + rank_i(d))).

    RRF only uses ranks, so it can combine cosine similarities and BM25 scores that live on
    completely different scales, without any tuning.
    """
    scores: dict[str, float] = defaultdict(float)
    chunks: dict[str, Chunk] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            scores[item.chunk.id] += 1.0 / (k + rank)
            chunks[item.chunk.id] = item.chunk
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [ScoredChunk(chunk=chunks[cid], score=score) for cid, score in ranked]


class InMemoryStore:
    def __init__(self, bm25_k1: float = 1.5, bm25_b: float = 0.75) -> None:
        self._docs: dict[str, Document] = {}
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None  # rows = L2-normalised chunk embeddings
        self._tokens: list[Counter[str]] = []
        self._lock = threading.Lock()
        self.k1, self.b = bm25_k1, bm25_b

    def _rebuild(self) -> None:
        if self._chunks:
            m = np.array([c.embedding for c in self._chunks], dtype=np.float32)
            norms = np.linalg.norm(m, axis=1, keepdims=True)
            self._matrix = m / np.where(norms == 0, 1, norms)
        else:
            self._matrix = None
        self._tokens = [Counter(tokenize(c.text)) for c in self._chunks]

    def add_document(self, doc: Document, chunks: list[Chunk]) -> None:
        with self._lock:
            self._docs[doc.id] = doc
            self._chunks.extend(chunks)
            self._rebuild()

    def list_documents(self) -> list[Document]:
        return sorted(self._docs.values(), key=lambda d: d.created_at)

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            if self._docs.pop(doc_id, None) is None:
                return False
            self._chunks = [c for c in self._chunks if c.doc_id != doc_id]
            self._rebuild()
            return True

    def vector_search(self, embedding: list[float], k: int) -> list[ScoredChunk]:
        if self._matrix is None:
            return []
        q = np.asarray(embedding, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        sims = self._matrix @ q
        top = np.argsort(-sims)[:k]
        return [ScoredChunk(chunk=self._chunks[i], score=float(sims[i])) for i in top]

    def keyword_search(self, query: str, k: int) -> list[ScoredChunk]:
        terms = set(tokenize(query))
        if not terms or not self._chunks:
            return []
        n = len(self._tokens)
        avg_len = sum(sum(t.values()) for t in self._tokens) / n
        df = {t: sum(1 for toks in self._tokens if t in toks) for t in terms}
        scored = []
        for i, toks in enumerate(self._tokens):
            length = sum(toks.values())
            score = 0.0
            for t in terms:
                tf = toks.get(t, 0)
                if not tf:
                    continue
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / avg_len))
            if score > 0:
                scored.append(ScoredChunk(chunk=self._chunks[i], score=score))
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:k]


class PgVectorStore:
    """Postgres + pgvector. Requires the `pgvector` extra: pip install -e '.[pgvector]'."""

    def __init__(self, database_url: str, embedding_dim: int) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        self._psycopg, self._register_vector = psycopg, register_vector
        self._url, self._dim = database_url, embedding_dim
        self._migrate()

    def _connect(self):
        conn = self._psycopg.connect(self._url, autocommit=True)
        self._register_vector(conn)
        return conn

    def _migrate(self) -> None:
        with self._psycopg.connect(self._url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id uuid PRIMARY KEY,
                    name text NOT NULL,
                    n_chunks int NOT NULL,
                    created_at timestamptz NOT NULL
                )"""
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    id uuid PRIMARY KEY,
                    doc_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    ordinal int NOT NULL,
                    text text NOT NULL,
                    page int,
                    embedding vector({int(self._dim)}) NOT NULL,
                    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
                )"""
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv)")

    def add_document(self, doc: Document, chunks: list[Chunk]) -> None:
        with self._connect() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO documents (id, name, n_chunks, created_at) VALUES (%s, %s, %s, %s)",
                (doc.id, doc.name, doc.n_chunks, doc.created_at),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (id, doc_id, ordinal, text, page, embedding) VALUES (%s, %s, %s, %s, %s, %s)",
                    [(c.id, c.doc_id, c.ordinal, c.text, c.page, np.asarray(c.embedding)) for c in chunks],
                )

    def list_documents(self) -> list[Document]:
        with self._connect() as conn:
            rows = conn.execute("SELECT id, name, n_chunks, created_at FROM documents ORDER BY created_at").fetchall()
        return [Document(id=str(r[0]), name=r[1], n_chunks=r[2], created_at=r[3]) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            return conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,)).rowcount > 0

    _SELECT = "SELECT c.id, c.doc_id, d.name, c.ordinal, c.text, c.page"

    @staticmethod
    def _row_to_scored(r) -> ScoredChunk:
        chunk = Chunk(id=str(r[0]), doc_id=str(r[1]), doc_name=r[2], ordinal=r[3], text=r[4], page=r[5])
        return ScoredChunk(chunk=chunk, score=float(r[6]))

    def vector_search(self, embedding: list[float], k: int) -> list[ScoredChunk]:
        q = np.asarray(embedding)
        with self._connect() as conn:
            rows = conn.execute(
                f"{self._SELECT}, 1 - (c.embedding <=> %s) AS score "
                "FROM chunks c JOIN documents d ON d.id = c.doc_id "
                "ORDER BY c.embedding <=> %s LIMIT %s",
                (q, q, k),
            ).fetchall()
        return [self._row_to_scored(r) for r in rows]

    def keyword_search(self, query: str, k: int) -> list[ScoredChunk]:
        # OR the terms together: natural-language questions rarely contain every word of the answer.
        terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t]
        if not terms:
            return []
        tsquery = " | ".join(terms)
        with self._connect() as conn:
            rows = conn.execute(
                f"{self._SELECT}, ts_rank_cd(c.tsv, q) AS score "
                "FROM chunks c JOIN documents d ON d.id = c.doc_id, to_tsquery('english', %s) q "
                "WHERE c.tsv @@ q ORDER BY score DESC LIMIT %s",
                (tsquery, k),
            ).fetchall()
        return [self._row_to_scored(r) for r in rows]
