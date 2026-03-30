A local RAG agent for indexing files and answering questions from retrieved context.

# Local RAG Agent

What it does:

- **Multi-Workspace Management**: Index and switch between multiple local knowledge bases.
- **Persistent Chat History**: All conversations and sessions are saved to a local SQLite database.
- **Built-in Web Dashboard**: A premium React-based UI for managing data and chatting.
- **Smart Context Retrieval**: Chunks text and uses vector search to find relevant information.
- **AI Integration**: Uses Ollama for local LLM power or falls back to local synthesis.

## Architecture

```mermaid
flowchart LR
  A[Files or folder] --> B[Loader]
  B --> C[Chunker]
  C --> D[Embeddings]
  D --> E[(Vector Store)]
  F[User UI] --> G[API Layer]
  G --> H[(SQLite DB)]
  H <--> G
  G <--> E
  G --> I[LLM / Ollama]
```

## Flow

`ingest -> chunk -> embed -> store -> retrieve -> answer`

1. `ingest`: read files from a folder or a single file.
2. `chunk`: split the source text into overlapping chunks.
3. `embed`: convert each chunk into a vector.
4. `store`: save chunks and vectors in SQLite or Qdrant.
5. `retrieve`: find the most relevant chunks for a question.
6. `answer`: generate a response from the retrieved context.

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

## Web Dashboard

The new fullstack dashboard is built with **FastAPI** and **React + Tailwind CSS**. It provides a glassmorphic interface for:
- Creating and managing multiple **Workspaces**.
- Viewing real-time document indexing progress.
- Engaging in persistent **Chat Sessions** with source citations.

To run the web app:

```bash
python -m local_rag_agent web
```

Then open `http://127.0.0.1:8000` in your browser.

![Web UI](assets/web-ui.png)

## CLI Demo

Index the sample docs:

```bash
python -m local_rag_agent index examples/sample_docs
```

Check the current index:

```bash
python -m local_rag_agent stats
```

Ask a question:

```bash
python -m local_rag_agent ask "What does the project do?"
```

Open an interactive chat:

```bash
python -m local_rag_agent chat
```

Start the web app:

```bash
python -m local_rag_agent web
```

## Example Query

Query:

```text
What does the project do?
```

Example answer:

```text
It reads files, chunks the text, creates embeddings, stores them in SQLite or Qdrant,
and answers questions from retrieved context.

Sources:
1. system_overview.md#1
2. engineering_playbook.md#1
```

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

If Ollama or Qdrant aren't available, it falls back to local hashing embeddings and SQLite.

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

## Troubleshooting

### Connection Issues (Ollama)
If you see "Connection refused" errors:
- Ensure Ollama is running (`ollama serve`)
- Check `OLLAMA_BASE_URL` in your `.env` (default is `http://localhost:11434`)
- Pull the required models first: `ollama pull llama3.1` and `ollama pull nomic-embed-text`

### Ingestion Errors
If files are being skipped:
- Check file sizes (only files < 5MB are indexed by default)
- Ensure the file extension is supported (see `loaders.py` for the list)
- Verify read permissions for the target folder

## Example Scenes

### 1. Developer Docs Assistant
Index your local clone of a library's documentation:
```bash
lrag index ./docs/react-native
```
Then ask: "How do I implement custom deep links in Android?"

### 2. Personal Knowledge Base
Index your vault of Obsidian/Markdown notes:
```bash
lrag index ~/Documents/Notes
```
Then ask: "What were my main takeaways from the project retrospective last month?"

## Run tests

```bash
python -m unittest discover -s tests -v
```
