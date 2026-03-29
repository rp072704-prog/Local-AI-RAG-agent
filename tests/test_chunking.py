from __future__ import annotations

import unittest

from local_rag_agent.chunking import normalize_text, split_text


class ChunkingTests(unittest.TestCase):
    def test_split_text_creates_overlapping_chunks(self) -> None:
        text = "Paragraph one.\n\n" + ("alpha beta gamma delta epsilon " * 40)
        chunks = split_text(text, chunk_size=120, overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 120 for chunk in chunks))
        self.assertTrue(chunks[0].startswith("Paragraph one."))

    def test_normalize_text_collapses_extra_whitespace(self) -> None:
        cleaned = normalize_text("hello\r\n\r\n\r\nworld  \n")
        self.assertEqual(cleaned, "hello\n\nworld")


if __name__ == "__main__":
    unittest.main()

