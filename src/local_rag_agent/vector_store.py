from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from math import sqrt
from pathlib import Path
import sqlite3
import threading
from typing import Protocol, Sequence

from .config import Settings
from .models import DocumentChunk, SearchHit

logger = logging.getLogger(__name__)


class VectorStore(Protocol):
    backend_name: str

    def upsert(self, chunks: Sequence[DocumentChunk], embeddings: Sequence[Sequence[float]]) -> None:
        ...

    def delete_by_source(self, source_path: str) -> None:
        ...

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[SearchHit]:
        ...

    def count(self) -> int:
        ...

    def clear(self) -> None:
        ...


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(l * r for l, r in zip(left, right))
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _chunk_from_row(row: sqlite3.Row) -> DocumentChunk:
    metadata = json.loads(row["metadata_json"])
    return DocumentChunk(
        id=row["id"],
        source_path=row["source_path"],
        chunk_index=int(row["chunk_index"]),
        text=row["content"],
        metadata=metadata,
    )


@dataclass(slots=True)
class SQLiteVectorStore:
    db_path: Path
    backend_name: str = "sqlite"
    _lock: threading.RLock = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.db_path = self.db_path.expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_source_path ON chunks(source_path)"
            )
            conn.commit()

    def upsert(self, chunks: Sequence[DocumentChunk], embeddings: Sequence[Sequence[float]]) -> None:
        rows = []
        for chunk, embedding in zip(chunks, embeddings):
            rows.append(
                (
                    chunk.id,
                    chunk.source_path,
                    chunk.chunk_index,
                    chunk.text,
                    json.dumps(chunk.metadata, ensure_ascii=False),
                    json.dumps([float(value) for value in embedding]),
                )
            )

        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO chunks (id, source_path, chunk_index, content, metadata_json, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    source_path=excluded.source_path,
                    chunk_index=excluded.chunk_index,
                    content=excluded.content,
                    metadata_json=excluded.metadata_json,
                    embedding_json=excluded.embedding_json,
                    updated_at=CURRENT_TIMESTAMP
                """,
                rows,
            )
            conn.commit()

    def delete_by_source(self, source_path: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE source_path = ?", (source_path,))
            conn.commit()

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[SearchHit]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, source_path, chunk_index, content, metadata_json, embedding_json FROM chunks"
            ).fetchall()

        hits: list[SearchHit] = []
        for row in rows:
            chunk = _chunk_from_row(row)
            embedding = json.loads(row["embedding_json"])
            score = _cosine_similarity(query_embedding, embedding)
            hits.append(SearchHit(score=score, chunk=chunk))

        hits.sort(key=lambda hit: (hit.score, hit.chunk.source_path, -hit.chunk.chunk_index), reverse=True)
        return hits[:top_k]

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS count FROM chunks").fetchone()
        return int(row["count"] if row is not None else 0)

    def clear(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM chunks")
            conn.commit()


def create_vector_store(settings: Settings) -> VectorStore:
    backend = settings.vector_backend
    if backend == "qdrant":
        from .integrations.qdrant import QdrantHTTPVectorStore

        try:
            return QdrantHTTPVectorStore(
                base_url=settings.qdrant_url,
                collection_name=settings.qdrant_collection,
                dimension=settings.embedding_dimension,
            )
        except Exception as exc:
            if not settings.allow_fallback:
                raise
            logger.warning("Falling back to SQLite because Qdrant is unavailable: %s", exc)
    return SQLiteVectorStore(settings.sqlite_path)
