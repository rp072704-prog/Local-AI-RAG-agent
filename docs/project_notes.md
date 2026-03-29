# Project Notes

This file collects implementation notes for the local RAG agent.

## Overview

The project ingests text files from a folder, splits them into chunks, generates embeddings, stores the chunks in SQLite or Qdrant, and answers questions from retrieved context.

## Components

- `src/local_rag_agent/cli.py`: command-line interface for indexing, querying, stats, and reset
- `src/local_rag_agent/chunking.py`: whitespace normalization and text chunking
- `src/local_rag_agent/loaders.py`: file discovery and document loading
- `src/local_rag_agent/embeddings.py`: hashing embeddings and optional Ollama embeddings
- `src/local_rag_agent/vector_store.py`: SQLite vector store and backend factory
- `src/local_rag_agent/llm.py`: Ollama chat support and fallback response generation
- `src/local_rag_agent/service.py`: orchestration layer for ingestion and retrieval
- `src/local_rag_agent/web.py`: FastAPI API and browser UI

## Runtime Behavior

- SQLite and hashing embeddings are the default local setup
- Ollama and Qdrant are optional
- If external services are unavailable and fallback is enabled, the app uses local implementations

## Tradeoffs

- SQLite keeps local development simple
- Qdrant is available for a more realistic vector store setup
- Hashing embeddings allow the project to run offline
- Ollama can be used when local model-backed responses are preferred

## Extension Ideas

- Add PDF support
- Add file upload support
- Add richer metadata filtering
- Add evaluation scripts for retrieval quality
