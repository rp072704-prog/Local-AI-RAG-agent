from __future__ import annotations

import re


_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+\n")


def normalize_text(text: str) -> str:
    """Normalize whitespace while keeping document structure readable."""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _TRAILING_SPACE_RE.sub("\n", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def _find_cut_point(text: str, start: int, hard_end: int, overlap: int) -> int:
    """Prefer a natural boundary near the end of the window."""

    lower_bound = max(start + 1, hard_end - max(200, overlap + 50))
    if lower_bound >= hard_end:
        return hard_end

    window = text[lower_bound:hard_end]
    for separator in ("\n\n", "\n", ". ", "; ", ", ", " "):
        index = window.rfind(separator)
        if index != -1:
            cut = lower_bound + index + len(separator)
            if cut > start:
                return cut
    return hard_end


def split_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks with separator-aware boundaries."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    overlap = max(0, min(overlap, chunk_size - 1))
    cleaned = normalize_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        remaining = len(cleaned) - start
        if remaining <= chunk_size:
            chunk = cleaned[start:].strip()
            if chunk:
                chunks.append(chunk)
            break

        hard_end = min(len(cleaned), start + chunk_size)
        cut = _find_cut_point(cleaned, start, hard_end, overlap)
        if cut <= start:
            cut = hard_end

        chunk = cleaned[start:cut].strip()
        if chunk:
            chunks.append(chunk)

        if cut >= len(cleaned):
            break

        next_start = cut - overlap
        if next_start <= start:
            next_start = cut if cut > start else start + chunk_size
        start = next_start

    return chunks

