from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class DocumentChunk:
    """A single chunk of source text ready for embedding."""

    id: str
    source_path: str
    chunk_index: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source_name(self) -> str:
        return Path(self.source_path).name


@dataclass(slots=True)
class SearchHit:
    """A retrieval result with a similarity score."""

    score: float
    chunk: DocumentChunk

    @property
    def citation(self) -> str:
        return f"{self.chunk.source_name}#{self.chunk.chunk_index + 1}"


@dataclass(slots=True)
class IngestionResult:
    """Summary of a file or directory ingestion run."""

    files_processed: int = 0
    files_indexed: int = 0
    chunks_indexed: int = 0
    skipped_files: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Answer:
    """Final answer returned by the RAG service."""

    question: str
    response: str
    hits: tuple[SearchHit, ...]
    model_name: str

