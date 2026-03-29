from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import os


def _env_bool(name: str, default: str = "0") -> bool:
    value = os.getenv(name, default).strip().lower()
    return value in {"1", "true", "yes", "on"}


def _env_int(name: str, default: str) -> int:
    return int(os.getenv(name, default))


@dataclass(slots=True)
class Settings:
    data_dir: Path
    sqlite_path: Path
    vector_backend: str
    allow_fallback: bool
    use_ollama: bool
    ollama_base_url: str
    ollama_chat_model: str
    ollama_embed_model: str
    qdrant_url: str
    qdrant_collection: str
    embedding_dimension: int
    chunk_size: int
    chunk_overlap: int
    top_k: int
    max_context_chars: int

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = Path(os.getenv("RAG_DATA_DIR", ".rag_data")).expanduser().resolve()
        sqlite_path = Path(os.getenv("RAG_SQLITE_PATH", str(data_dir / "index.sqlite3"))).expanduser()
        return cls(
            data_dir=data_dir,
            sqlite_path=sqlite_path.resolve(),
            vector_backend=os.getenv("RAG_VECTOR_BACKEND", "sqlite").strip().lower(),
            allow_fallback=_env_bool("RAG_ALLOW_FALLBACK", "1"),
            use_ollama=_env_bool("RAG_USE_OLLAMA", "0"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", "llama3.1"),
            ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/"),
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "documents"),
            embedding_dimension=_env_int("RAG_EMBEDDING_DIMENSION", "768"),
            chunk_size=_env_int("RAG_CHUNK_SIZE", "1000"),
            chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", "150"),
            top_k=_env_int("RAG_TOP_K", "4"),
            max_context_chars=_env_int("RAG_MAX_CONTEXT_CHARS", "8000"),
        )

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    settings = Settings.from_env()
    settings.ensure_directories()
    return settings


def resolve_settings(
    settings: Settings | None = None,
    *,
    data_dir: Path | str | None = None,
    sqlite_path: Path | str | None = None,
    vector_backend: str | None = None,
    use_ollama: bool | None = None,
) -> Settings:
    resolved = settings or load_settings()
    updates: dict[str, object] = {}

    if data_dir is not None:
        updates["data_dir"] = Path(data_dir).expanduser().resolve()
    if sqlite_path is not None:
        updates["sqlite_path"] = Path(sqlite_path).expanduser().resolve()
    if vector_backend is not None:
        updates["vector_backend"] = vector_backend
    if use_ollama is not None:
        updates["use_ollama"] = use_ollama

    if updates:
        resolved = replace(resolved, **updates)

    resolved.ensure_directories()
    return resolved
