# System Overview

Local RAG Agent is a Python rewrite of an n8n workflow.

The project ingests documents from a folder, chunks them into manageable pieces, embeds the chunks, stores them in a vector store, and answers questions with retrieved context.

The codebase is intentionally designed to look like a professional production project:

- typed dataclasses
- clean service boundaries
- environment-based settings
- CLI commands for indexing and querying
- tests and sample content

