from __future__ import annotations

from pathlib import Path
import unittest

from fastapi.testclient import TestClient

from local_rag_agent.config import Settings
from local_rag_agent.models import Answer, DocumentChunk, IngestionResult, SearchHit
from local_rag_agent.web import create_app


class FakeWebAgent:
    def __init__(self) -> None:
        self.settings = Settings(
            data_dir=Path.cwd() / "test_artifacts",
            sqlite_path=Path.cwd() / "test_artifacts" / "web_ui.sqlite3",
            vector_backend="sqlite",
            allow_fallback=True,
            use_ollama=False,
            ollama_base_url="http://localhost:11434",
            ollama_chat_model="llama3.1",
            ollama_embed_model="nomic-embed-text",
            qdrant_url="http://localhost:6333",
            qdrant_collection="documents",
            embedding_dimension=768,
            chunk_size=1000,
            chunk_overlap=150,
            top_k=4,
            max_context_chars=8000,
        )
        self.index_paths: list[str] = []
        self.reset_called = False

    def ingest_path(self, path: Path | str) -> IngestionResult:
        self.index_paths.append(str(path))
        return IngestionResult(
            files_processed=1,
            files_indexed=1,
            chunks_indexed=2,
            skipped_files=[],
        )

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        chunk = DocumentChunk(
            id="chunk-1",
            source_path=str(Path.cwd() / "examples" / "sample_docs" / "system_overview.md"),
            chunk_index=0,
            text="The project ingests files, creates embeddings, and answers questions.",
            metadata={"file_name": "system_overview.md"},
        )
        hit = SearchHit(score=0.987, chunk=chunk)
        return Answer(
            question=question,
            response=f"Answer for: {question}",
            hits=(hit,),
            model_name="fake-model",
        )

    def stats(self) -> dict[str, object]:
        return {
            "backend": "sqlite",
            "documents": 2,
            "embedding_model": "hashing-768",
            "chat_model": "fake-model",
        }

    def reset_index(self) -> None:
        self.reset_called = True


class WebApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = FakeWebAgent()
        self.client = TestClient(create_app(agent=self.agent))

    def test_homepage_renders(self) -> None:
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("Local RAG Agent", response.text)
        self.assertIn("Index documents", response.text)

    def test_api_endpoints_return_expected_payloads(self) -> None:
        stats_response = self.client.get("/api/stats")
        index_response = self.client.post("/api/index", json={"path": "examples/sample_docs"})
        ask_response = self.client.post("/api/ask", json={"question": "What does it do?", "top_k": 2})
        reset_response = self.client.post("/api/reset")

        self.assertEqual(stats_response.status_code, 200)
        self.assertEqual(stats_response.json()["backend"], "sqlite")

        self.assertEqual(index_response.status_code, 200)
        self.assertEqual(index_response.json()["files_indexed"], 1)
        self.assertEqual(Path(self.agent.index_paths[-1]).as_posix(), "examples/sample_docs")

        self.assertEqual(ask_response.status_code, 200)
        self.assertEqual(ask_response.json()["model_name"], "fake-model")
        self.assertEqual(ask_response.json()["hits"][0]["citation"], "system_overview.md#1")

        self.assertEqual(reset_response.status_code, 200)
        self.assertTrue(self.agent.reset_called)


if __name__ == "__main__":
    unittest.main()
