from __future__ import annotations

from pathlib import Path
import shutil
from uuid import uuid4
import unittest

from local_rag_agent.loaders import build_chunks, discover_documents


class LoaderTests(unittest.TestCase):
    def test_discover_documents_ignores_noise(self) -> None:
        root = Path.cwd() / "test_artifacts" / uuid4().hex
        root.mkdir(parents=True, exist_ok=True)
        try:
            (root / "keep.md").write_text("hello", encoding="utf-8")
            (root / ".git").mkdir()
            (root / ".git" / "ignore.md").write_text("nope", encoding="utf-8")
            (root / "node_modules").mkdir()
            (root / "node_modules" / "ignore.md").write_text("nope", encoding="utf-8")

            docs = discover_documents(root)
            self.assertEqual([path.name for path in docs], ["keep.md"])
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_build_chunks_adds_metadata(self) -> None:
        root = Path.cwd() / "test_artifacts" / uuid4().hex
        root.mkdir(parents=True, exist_ok=True)
        try:
            path = root / "example.md"
            path.write_text("First line.\n\nSecond line.", encoding="utf-8")

            chunks = build_chunks(path, chunk_size=20, overlap=5)

            self.assertGreaterEqual(len(chunks), 1)
            self.assertTrue(all(chunk.source_path.endswith("example.md") for chunk in chunks))
            self.assertTrue(all("content_hash" in chunk.metadata for chunk in chunks))
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
