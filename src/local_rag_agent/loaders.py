from __future__ import annotations

from hashlib import sha1
from pathlib import Path
import json

from .chunking import split_text
from .models import DocumentChunk


SUPPORTED_TEXT_EXTENSIONS = {
    ".csv",
    ".html",
    ".htm",
    ".ini",
    ".json",
    ".log",
    ".md",
    ".py",
    ".rst",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}

IGNORED_PARTS = {
    ".git",
    ".qodo",
    ".ruff_cache",
    ".pytest_cache",
    ".mypy_cache",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
}

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5MB


def normalize_source_path(path: Path | str) -> str:
    return str(Path(path).expanduser().resolve())


def is_supported_text_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_TEXT_EXTENSIONS


def discover_documents(root: Path | str) -> list[Path]:
    root_path = Path(root).expanduser().resolve()
    if root_path.is_file():
        return [root_path] if is_supported_text_file(root_path) else []
    if not root_path.exists():
        raise FileNotFoundError(f"Document root does not exist: {root_path}")

    documents: list[Path] = []
    for path in sorted(root_path.rglob("*")):
        if not path.is_file():
            continue
        if any(part in IGNORED_PARTS or part.startswith(".") for part in path.parts):
            continue
        if not is_supported_text_file(path):
            continue

        try:
            size = path.stat().st_size
            if size == 0:
                continue
            if size > MAX_FILE_SIZE:
                continue
            documents.append(path)
        except OSError:
            continue
    return documents


def load_document_text(path: Path) -> str:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return text
        return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    return text


def _content_hash(text: str) -> str:
    return sha1(text.encode("utf-8")).hexdigest()


def build_chunks(path: Path, chunk_size: int, overlap: int) -> list[DocumentChunk]:
    """Load a file and convert it into stable, metadata-rich chunks."""

    resolved = path.expanduser().resolve()
    text = load_document_text(resolved)
    normalized_source = normalize_source_path(resolved)
    content_hash = _content_hash(text)
    file_stats = resolved.stat()
    metadata = {
        "content_hash": content_hash,
        "extension": resolved.suffix.lower(),
        "file_name": resolved.name,
        "file_size": file_stats.st_size,
        "modified_time": file_stats.st_mtime,
    }

    chunks: list[DocumentChunk] = []
    for index, chunk_text in enumerate(split_text(text, chunk_size=chunk_size, overlap=overlap)):
        chunk_id = sha1(
            f"{normalized_source}:{content_hash}:{index}:{chunk_text}".encode("utf-8")
        ).hexdigest()
        chunk_metadata = dict(metadata)
        chunk_metadata["chunk_index"] = index
        chunks.append(
            DocumentChunk(
                id=chunk_id,
                source_path=normalized_source,
                chunk_index=index,
                text=chunk_text,
                metadata=chunk_metadata,
            )
        )
    return chunks

