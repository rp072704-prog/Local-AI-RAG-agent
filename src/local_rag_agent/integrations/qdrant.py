from __future__ import annotations

from dataclasses import dataclass
import json
import urllib.error
import urllib.request
from typing import Sequence

from ..models import DocumentChunk, SearchHit


def _request_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict | None = None,
    timeout: float = 30.0,
) -> dict:
    url = f"{base_url.rstrip('/')}{path}"
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8") or "{}"
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise FileNotFoundError(url) from exc
        raise RuntimeError(f"Qdrant request failed for {url}: {exc}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach Qdrant at {url}: {exc}") from exc


@dataclass(slots=True)
class QdrantHTTPVectorStore:
    base_url: str
    collection_name: str
    dimension: int
    backend_name: str = "qdrant"
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        self.ensure_collection()

    def ensure_collection(self) -> None:
        try:
            _request_json(self.base_url, "GET", f"/collections/{self.collection_name}", timeout=self.timeout_seconds)
        except FileNotFoundError:
            _request_json(
                self.base_url,
                "PUT",
                f"/collections/{self.collection_name}",
                payload={"vectors": {"size": self.dimension, "distance": "Cosine"}},
                timeout=self.timeout_seconds,
            )

    def upsert(self, chunks: Sequence[DocumentChunk], embeddings: Sequence[Sequence[float]]) -> None:
        points = []
        for chunk, embedding in zip(chunks, embeddings):
            payload = dict(chunk.metadata)
            payload.update(
                {
                    "source_path": chunk.source_path,
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.text,
                }
            )
            points.append({"id": chunk.id, "vector": list(embedding), "payload": payload})
        _request_json(
            self.base_url,
            "PUT",
            f"/collections/{self.collection_name}/points?wait=true",
            payload={"points": points},
            timeout=self.timeout_seconds,
        )

    def delete_by_source(self, source_path: str) -> None:
        _request_json(
            self.base_url,
            "POST",
            f"/collections/{self.collection_name}/points/delete?wait=true",
            payload={
                "filter": {
                    "must": [
                        {
                            "key": "source_path",
                            "match": {"value": source_path},
                        }
                    ]
                }
            },
            timeout=self.timeout_seconds,
        )

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[SearchHit]:
        response = _request_json(
            self.base_url,
            "POST",
            f"/collections/{self.collection_name}/points/search",
            payload={
                "vector": list(query_embedding),
                "limit": top_k,
                "with_payload": True,
                "with_vectors": False,
            },
            timeout=self.timeout_seconds,
        )
        results = response.get("result", [])
        hits: list[SearchHit] = []
        for item in results:
            payload = item.get("payload", {})
            chunk = DocumentChunk(
                id=str(item.get("id")),
                source_path=str(payload.get("source_path", "")),
                chunk_index=int(payload.get("chunk_index", 0)),
                text=str(payload.get("content", "")),
                metadata={
                    key: value
                    for key, value in payload.items()
                    if key not in {"source_path", "chunk_index", "content"}
                },
            )
            hits.append(SearchHit(score=float(item.get("score", 0.0)), chunk=chunk))
        return hits

    def count(self) -> int:
        response = _request_json(
            self.base_url,
            "GET",
            f"/collections/{self.collection_name}",
            timeout=self.timeout_seconds,
        )
        result = response.get("result", {})
        return int(result.get("points_count", result.get("vectors_count", 0)))

    def clear(self) -> None:
        _request_json(
            self.base_url,
            "DELETE",
            f"/collections/{self.collection_name}",
            timeout=self.timeout_seconds,
        )
        self.ensure_collection()

