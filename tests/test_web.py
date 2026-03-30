from __future__ import annotations

from pathlib import Path
import shutil
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from local_rag_agent.config import Settings
from local_rag_agent.models import Answer, DocumentChunk, IngestionResult, SearchHit
from local_rag_agent.web import create_app


class FakeWebAgent:
    def __init__(self, tmp_path: Path) -> None:
        self.settings = Settings(
            data_dir=tmp_path / "data",
            sqlite_path=tmp_path / "web_ui.sqlite3",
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
            source_path="system_overview.md",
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


class WebApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path.cwd() / "test_artifacts" / uuid4().hex
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.agent = FakeWebAgent(self.tmp_dir)
        self.client = TestClient(create_app(settings=self.agent.settings, agent=self.agent))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_homepage_renders(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        # New branding checks
        self.assertIn("Local RAG", response.text)
        self.assertIn("Enterprise", response.text)

    def test_api_endpoints_workflow(self) -> None:
        # 1. Stats
        stats_response = self.client.get("/api/stats")
        self.assertEqual(stats_response.status_code, 200)
        self.assertEqual(stats_response.json()["backend"], "sqlite")

        # 2. Create Project
        proj_payload = {"name": "Test Project", "path": "examples/sample_docs"}
        proj_response = self.client.post("/api/projects", json=proj_payload)
        self.assertEqual(proj_response.status_code, 200)
        project_id = proj_response.json()["id"]

        # 3. Index Project
        index_response = self.client.post(f"/api/projects/{project_id}/index")
        self.assertEqual(index_response.status_code, 200)
        self.assertEqual(index_response.json()["files_indexed"], 1)

        # 4. Create Session
        sess_payload = {"project_id": project_id, "title": "Test Chat"}
        sess_response = self.client.post("/api/sessions", json=sess_payload)
        self.assertEqual(sess_response.status_code, 200)
        session_id = sess_response.json()["id"]

        # 5. Ask in Session
        ask_payload = {"question": "What does it do?", "top_k": 2}
        ask_response = self.client.post(f"/api/sessions/{session_id}/ask", json=ask_payload)
        self.assertEqual(ask_response.status_code, 200)
        self.assertEqual(ask_response.json()["model_name"], "fake-model")
        self.assertEqual(ask_response.json()["hits"][0]["citation"], "system_overview.md#1")

        # 6. List Messages
        msg_response = self.client.get(f"/api/sessions/{session_id}/messages")
        self.assertEqual(msg_response.status_code, 200)
        self.assertEqual(len(msg_response.json()), 2) # User + Assistant


if __name__ == "__main__":
    unittest.main()
