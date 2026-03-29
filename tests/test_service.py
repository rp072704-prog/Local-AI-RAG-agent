from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import shutil
import unittest
from uuid import uuid4

from local_rag_agent.config import Settings
from local_rag_agent.service import LocalRAGAgent
from local_rag_agent.vector_store import SQLiteVectorStore


@dataclass(slots=True)
class FakeEmbeddingProvider:
    dimension: int = 8
    model_name: str = "fake-embedding"

    def embed(self, texts):
        vectors = []
        for text in texts:
            text_lower = text.lower()
            vectors.append(
                [
                    1.0 if "docker" in text_lower else 0.0,
                    1.0 if "pytest" in text_lower else 0.0,
                    1.0 if "vector" in text_lower else 0.0,
                    1.0 if "cli" in text_lower else 0.0,
                    1.0 if "react" in text_lower else 0.0,
                    1.0 if "typescript" in text_lower else 0.0,
                    1.0 if "qdrant" in text_lower else 0.0,
                    1.0 if "ollama" in text_lower else 0.0,
                ]
            )
        return vectors


@dataclass(slots=True)
class CapturingChatModel:
    model_name: str = "fake-chat"
    captured_context: list[str] = field(default_factory=list)

    def answer(self, question: str, context: str, hits):
        self.captured_context.append(context)
        return f"question={question}\ncontext={context}"


class ServiceTests(unittest.TestCase):
    def _build_agent(self, tmp_path: Path) -> tuple[LocalRAGAgent, CapturingChatModel]:
        settings = Settings(
            data_dir=tmp_path / "data",
            sqlite_path=tmp_path / "index.sqlite3",
            vector_backend="sqlite",
            allow_fallback=True,
            use_ollama=False,
            ollama_base_url="http://localhost:11434",
            ollama_chat_model="llama3.1",
            ollama_embed_model="nomic-embed-text",
            qdrant_url="http://localhost:6333",
            qdrant_collection="documents",
            embedding_dimension=8,
            chunk_size=80,
            chunk_overlap=10,
            top_k=3,
            max_context_chars=2000,
        )
        settings.ensure_directories()
        embeddings = FakeEmbeddingProvider()
        vector_store = SQLiteVectorStore(settings.sqlite_path)
        chat_model = CapturingChatModel()
        agent = LocalRAGAgent(
            settings=settings,
            embeddings=embeddings,
            vector_store=vector_store,
            chat_model=chat_model,
        )
        return agent, chat_model

    def test_ingest_then_reindex_replaces_old_chunks(self) -> None:
        root = Path.cwd() / "test_artifacts" / uuid4().hex
        root.mkdir(parents=True, exist_ok=True)
        try:
            doc = root / "notes.md"
            doc.write_text("Docker Compose powers the deployment.\n", encoding="utf-8")

            agent, _ = self._build_agent(root)
            first = agent.ingest_path(doc)
            self.assertEqual(first.files_indexed, 1)
            initial_count = agent.vector_store.count()
            self.assertGreater(initial_count, 0)

            doc.write_text("React and TypeScript power the frontend.\n", encoding="utf-8")
            second = agent.ingest_path(doc)
            self.assertEqual(second.files_indexed, 1)
            self.assertEqual(agent.vector_store.count(), initial_count)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_ask_uses_retrieved_context(self) -> None:
        root = Path.cwd() / "test_artifacts" / uuid4().hex
        root.mkdir(parents=True, exist_ok=True)
        try:
            (root / "ops.md").write_text(
                "Docker Compose is used for local development and deployment.",
                encoding="utf-8",
            )
            (root / "frontend.md").write_text(
                "React and TypeScript are used for the user interface.",
                encoding="utf-8",
            )

            agent, chat_model = self._build_agent(root)
            agent.ingest_path(root)
            answer = agent.ask("What is used for Docker deployment?")

            self.assertIn("Docker Compose", answer.response)
            self.assertTrue(chat_model.captured_context)
            self.assertIn("ops.md", chat_model.captured_context[-1])
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
