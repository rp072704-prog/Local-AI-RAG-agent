# Local RAG Agent

This project turns the provided n8n workflow into a Python package for local RAG experiments.

It can:

- ingest files from a folder
- chunk the text
- generate embeddings
- store vectors in SQLite or Qdrant
- answer questions from retrieved context
- use Ollama when available
- fall back to local behavior when external services are unavailable

## Quickstart

1. Create a virtual environment and install the package:

```bash
python -m pip install -e .
```

2. Copy the sample environment file:

```bash
copy .env.example .env
```

3. Index the sample docs:

```bash
python -m local_rag_agent index examples/sample_docs
```

4. Ask a question:

```bash
python -m local_rag_agent ask "What does the project do?"
```

5. Open an interactive chat session:

```bash
python -m local_rag_agent chat
```

## Web UI

Start the FastAPI app:

```bash
python -m local_rag_agent web
```

Then open `http://127.0.0.1:8000` in a browser.

## Configuration

Copy `.env.example` to `.env` and adjust settings as needed.

Important options:

- `RAG_VECTOR_BACKEND=sqlite|qdrant`
- `RAG_USE_OLLAMA=0|1`
- `RAG_SQLITE_PATH=.rag_data/index.sqlite3`
- `OLLAMA_BASE_URL=http://localhost:11434`
- `QDRANT_URL=http://localhost:6333`

## Ollama and Qdrant

```bash
docker compose up -d
```

Then set:

- `RAG_USE_OLLAMA=1`
- `RAG_VECTOR_BACKEND=qdrant`

Pull the models you want inside Ollama, for example:

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

If Ollama or Qdrant are unavailable, the project uses local hashing embeddings and SQLite.

## Project structure

```text
src/local_rag_agent/
  chunking.py       # recursive chunking logic
  config.py         # environment-driven settings
  embeddings.py     # hashing + Ollama embeddings
  llm.py            # Ollama chat + fallback synthesis
  loaders.py        # file discovery and document loading
  models.py         # typed domain objects
  service.py        # orchestration layer
  vector_store.py   # SQLite store and store factory
  cli.py            # command-line entry point
  web.py            # FastAPI API and browser UI
  integrations/
    qdrant.py       # Qdrant HTTP adapter
```

## Run tests

```bash
python -m unittest discover -s tests -v
```
