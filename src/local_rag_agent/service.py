from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import logging

from .config import Settings, load_settings
from .embeddings import EmbeddingProvider, create_embedding_provider
from .loaders import build_chunks, discover_documents, normalize_source_path
from .llm import ChatModel, create_chat_model
from .models import Answer, IngestionResult, SearchHit
from .vector_store import VectorStore, create_vector_store

logger = logging.getLogger(__name__)


def _format_context(hits: Sequence[SearchHit], max_chars: int) -> str:
    sections: list[str] = []
    total_chars = 0
    for index, hit in enumerate(hits, start=1):
        section = f"[{index}] {hit.citation} | score={hit.score:.3f}\n{hit.chunk.text.strip()}"
        if sections and total_chars + len(section) > max_chars:
            break
        sections.append(section)
        total_chars += len(section)
    return "\n\n".join(sections)


@dataclass(slots=True)
class LocalRAGAgent:
    """High-level orchestration for ingestion, retrieval, and answer generation."""

    settings: Settings
    embeddings: EmbeddingProvider
    vector_store: VectorStore
    chat_model: ChatModel

    def ingest_path(self, path: Path | str) -> IngestionResult:
        path_obj = Path(path).expanduser().resolve()
        result = IngestionResult()

        paths = discover_documents(path_obj)
        if path_obj.is_file():
            paths = [path_obj] if paths else []

        if not paths:
            logger.warning("No documents found at %s", path_obj)
            return result

        logger.info("Starting ingestion of %d files from %s", len(paths), path_obj)
        for file_path in paths:
            result.files_processed += 1
            try:
                chunks = build_chunks(
                    file_path,
                    chunk_size=self.settings.chunk_size,
                    overlap=self.settings.chunk_overlap,
                )
                if not chunks:
                    result.skipped_files.append(str(file_path))
                    continue

                source_path = normalize_source_path(file_path)
                self.vector_store.delete_by_source(source_path)
                embeddings = self.embeddings.embed([chunk.text for chunk in chunks])
                self.vector_store.upsert(chunks, embeddings)

                result.files_indexed += 1
                result.chunks_indexed += len(chunks)
            except Exception as exc:
                logger.exception("Failed to ingest %s", file_path)
                result.skipped_files.append(f"{file_path} ({exc})")

        logger.info(
            "Ingestion complete: %d/%d files indexed, %d chunks created",
            result.files_indexed,
            result.files_processed,
            result.chunks_indexed,
        )
        return result

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        query = question.strip()
        if not query:
            raise ValueError("question must not be empty")

        top_k = top_k or self.settings.top_k
        query_embedding = self.embeddings.embed([query])[0]
        hits = tuple(self.vector_store.search(query_embedding, top_k=top_k))
        context = _format_context(hits, self.settings.max_context_chars)
        response = self.chat_model.answer(query, context, hits)
        return Answer(question=query, response=response, hits=hits, model_name=self.chat_model.model_name)

    def stats(self) -> dict[str, object]:
        return {
            "backend": self.vector_store.backend_name,
            "documents": self.vector_store.count(),
            "embedding_model": self.embeddings.model_name,
            "chat_model": self.chat_model.model_name,
        }

    def reset_index(self) -> None:
        self.vector_store.clear()


def create_agent(settings: Settings | None = None) -> LocalRAGAgent:
    resolved = settings or load_settings()
    resolved.ensure_directories()
    return LocalRAGAgent(
        settings=resolved,
        embeddings=create_embedding_provider(resolved),
        vector_store=create_vector_store(resolved),
        chat_model=create_chat_model(resolved),
    )

