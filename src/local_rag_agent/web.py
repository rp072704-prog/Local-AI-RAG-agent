from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from textwrap import dedent
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import uvicorn

from .config import Settings, resolve_settings
from .models import Answer, SearchHit
from .service import LocalRAGAgent, create_agent


class IndexRequest(BaseModel):
    path: str = Field(..., min_length=1, description="File or directory to index")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to ask")
    top_k: int | None = Field(default=None, ge=1, le=20, description="Optional retrieval depth")


class IndexResponse(BaseModel):
    path: str
    files_processed: int
    files_indexed: int
    chunks_indexed: int
    skipped_files: list[str]


class StatsResponse(BaseModel):
    backend: str
    documents: int
    embedding_model: str
    chat_model: str


class SearchHitResponse(BaseModel):
    citation: str
    score: float
    source_path: str
    chunk_index: int
    text: str
    metadata: dict[str, Any]


class AskResponse(BaseModel):
    question: str
    response: str
    model_name: str
    hits: list[SearchHitResponse]


class MessageResponse(BaseModel):
    message: str


def _render_homepage() -> str:
    return dedent(
        """
        <!doctype html>
        <html lang="en">
        <head>
          <meta charset="utf-8" />
          <meta name="viewport" content="width=device-width, initial-scale=1" />
          <title>Local RAG Agent</title>
          <style>
            :root {
              color-scheme: light;
              --bg: #f3efe6;
              --bg-2: #e7edf0;
              --panel: rgba(255, 255, 255, 0.76);
              --text: #172033;
              --muted: #5f6978;
              --accent: #0f766e;
              --accent-2: #d97706;
              --danger: #b45309;
              --border: rgba(23, 32, 51, 0.12);
              --shadow: 0 24px 80px rgba(23, 32, 51, 0.12);
            }

            * {
              box-sizing: border-box;
            }

            html,
            body {
              margin: 0;
              min-height: 100%;
            }

            body {
              font-family: "Segoe UI", "Trebuchet MS", sans-serif;
              color: var(--text);
              background:
                radial-gradient(circle at top left, rgba(15, 118, 110, 0.15), transparent 36%),
                radial-gradient(circle at top right, rgba(217, 119, 6, 0.14), transparent 28%),
                linear-gradient(135deg, var(--bg), var(--bg-2));
              background-attachment: fixed;
            }

            body::before {
              content: "";
              position: fixed;
              inset: 0;
              pointer-events: none;
              background-image:
                linear-gradient(rgba(23, 32, 51, 0.03) 1px, transparent 1px),
                linear-gradient(90deg, rgba(23, 32, 51, 0.03) 1px, transparent 1px);
              background-size: 32px 32px;
              mask-image: linear-gradient(to bottom, rgba(0, 0, 0, 0.9), transparent 80%);
            }

            .shell {
              position: relative;
              z-index: 1;
              max-width: 1240px;
              margin: 0 auto;
              padding: 32px 20px 40px;
            }

            header {
              display: flex;
              justify-content: space-between;
              align-items: flex-start;
              gap: 20px;
              margin-bottom: 24px;
            }

            .eyebrow {
              font-size: 0.75rem;
              letter-spacing: 0.16em;
              text-transform: uppercase;
              color: var(--accent);
              font-weight: 700;
            }

            h1 {
              margin: 10px 0 12px;
              font-size: clamp(2.2rem, 4vw, 4rem);
              line-height: 1.02;
            }

            .lede {
              margin: 0;
              max-width: 72ch;
              color: var(--muted);
              line-height: 1.7;
              font-size: 1.02rem;
            }

            .badges {
              display: flex;
              flex-wrap: wrap;
              gap: 10px;
              justify-content: flex-end;
            }

            .badge {
              padding: 10px 14px;
              border-radius: 999px;
              background: rgba(255, 255, 255, 0.72);
              border: 1px solid var(--border);
              box-shadow: 0 8px 30px rgba(23, 32, 51, 0.06);
              color: var(--muted);
              font-size: 0.92rem;
              white-space: nowrap;
            }

            .grid {
              display: grid;
              grid-template-columns: 1.15fr 0.85fr;
              gap: 18px;
            }

            .card {
              background: var(--panel);
              backdrop-filter: blur(18px);
              border: 1px solid var(--border);
              border-radius: 26px;
              box-shadow: var(--shadow);
              padding: 24px;
            }

            .card h2 {
              margin: 0 0 8px;
              font-size: 1.15rem;
            }

            .card p {
              margin: 0;
              color: var(--muted);
              line-height: 1.65;
            }

            .stack {
              display: grid;
              gap: 18px;
            }

            .field {
              display: grid;
              gap: 8px;
              margin-top: 16px;
            }

            label {
              font-size: 0.92rem;
              font-weight: 700;
            }

            input,
            textarea {
              width: 100%;
              border: 1px solid rgba(23, 32, 51, 0.14);
              border-radius: 18px;
              background: rgba(255, 255, 255, 0.88);
              color: var(--text);
              font: inherit;
              padding: 14px 16px;
              outline: none;
              transition: border-color 120ms ease, box-shadow 120ms ease;
            }

            input:focus,
            textarea:focus {
              border-color: rgba(15, 118, 110, 0.4);
              box-shadow: 0 0 0 4px rgba(15, 118, 110, 0.12);
            }

            textarea {
              min-height: 170px;
              resize: vertical;
            }

            .row {
              display: flex;
              flex-wrap: wrap;
              gap: 12px;
              margin-top: 16px;
            }

            button {
              border: 0;
              border-radius: 999px;
              padding: 12px 18px;
              font: inherit;
              font-weight: 700;
              cursor: pointer;
              color: white;
              background: linear-gradient(135deg, var(--accent), #115e59);
              box-shadow: 0 14px 30px rgba(15, 118, 110, 0.25);
              transition: transform 120ms ease, opacity 120ms ease, box-shadow 120ms ease;
            }

            button:hover {
              transform: translateY(-1px);
              box-shadow: 0 16px 38px rgba(15, 118, 110, 0.28);
            }

            button:disabled {
              cursor: not-allowed;
              opacity: 0.65;
              transform: none;
              box-shadow: none;
            }

            .secondary {
              background: rgba(255, 255, 255, 0.7);
              color: var(--text);
              border: 1px solid var(--border);
              box-shadow: none;
            }

            .danger {
              background: linear-gradient(135deg, var(--danger), #92400e);
            }

            .status {
              min-height: 24px;
              margin-top: 12px;
              color: var(--muted);
              font-size: 0.95rem;
            }

            .status.error {
              color: #9a3412;
            }

            .stat-grid {
              display: grid;
              grid-template-columns: repeat(2, minmax(0, 1fr));
              gap: 12px;
              margin-top: 18px;
            }

            .stat {
              border-radius: 18px;
              border: 1px solid var(--border);
              background: rgba(255, 255, 255, 0.72);
              padding: 16px;
            }

            .stat small {
              display: block;
              margin-bottom: 8px;
              text-transform: uppercase;
              letter-spacing: 0.14em;
              color: var(--muted);
              font-size: 0.72rem;
            }

            .stat strong {
              display: block;
              font-size: 1.08rem;
            }

            .sources {
              display: grid;
              gap: 12px;
              margin-top: 16px;
            }

            .source {
              border: 1px solid var(--border);
              background: rgba(255, 255, 255, 0.74);
              border-radius: 18px;
              padding: 14px 15px;
            }

            .source-meta {
              display: flex;
              justify-content: space-between;
              gap: 12px;
              color: var(--muted);
              font-size: 0.88rem;
              margin-bottom: 10px;
            }

            .source p {
              margin: 0;
              color: var(--text);
              line-height: 1.6;
            }

            .answer {
              margin-top: 16px;
              padding: 18px;
              border-radius: 20px;
              border: 1px solid rgba(15, 118, 110, 0.18);
              background: rgba(15, 118, 110, 0.08);
              line-height: 1.7;
              white-space: pre-wrap;
            }

            .footer {
              color: var(--muted);
              font-size: 0.92rem;
              margin-top: 18px;
              padding: 0 4px;
            }

            @media (max-width: 960px) {
              header {
                flex-direction: column;
              }

              .badges {
                justify-content: flex-start;
              }

              .grid {
                grid-template-columns: 1fr;
              }

              .stat-grid {
                grid-template-columns: 1fr;
              }
            }
          </style>
        </head>
        <body>
          <div class="shell">
            <header>
              <div>
                <div class="eyebrow">Local-first RAG</div>
                <h1>Local RAG Agent</h1>
                <p class="lede">
                  Index a folder, ask questions, and inspect retrieved sources from the same
                  backend used by the CLI. The UI talks to the local API, so it stays simple to
                  run and easy to extend.
                </p>
              </div>
              <div class="badges">
                <div class="badge" id="badge-backend">backend: loading</div>
                <div class="badge" id="badge-model">model: loading</div>
              </div>
            </header>

            <section class="grid">
              <div class="stack">
                <div class="card">
                  <h2>Index documents</h2>
                  <p>Use a file or folder path that exists on the machine running the server.</p>
                  <div class="field">
                    <label for="index-path">Path</label>
                    <input
                      id="index-path"
                      type="text"
                      value="examples/sample_docs"
                      placeholder="C:\\path\\to\\documents"
                    />
                  </div>
                  <div class="row">
                    <button id="index-button">Index</button>
                    <button id="refresh-button" class="secondary">Refresh stats</button>
                  </div>
                  <div id="index-status" class="status"></div>
                </div>

                <div class="card">
                  <h2>Ask a question</h2>
                  <div class="field">
                    <label for="question">Question</label>
                    <textarea id="question" placeholder="What does the project do?"></textarea>
                  </div>
                  <div class="field">
                    <label for="top-k">Top K</label>
                    <input id="top-k" type="number" min="1" max="20" placeholder="4" />
                  </div>
                  <div class="row">
                    <button id="ask-button">Ask</button>
                  </div>
                  <div id="ask-status" class="status"></div>
                  <div id="answer" class="answer" hidden></div>
                  <div id="sources" class="sources"></div>
                </div>
              </div>

              <div class="stack">
                <div class="card">
                  <h2>Current stats</h2>
                  <div class="stat-grid">
                    <div class="stat">
                      <small>Backend</small>
                      <strong id="stat-backend">-</strong>
                    </div>
                    <div class="stat">
                      <small>Documents</small>
                      <strong id="stat-documents">-</strong>
                    </div>
                    <div class="stat">
                      <small>Embedding model</small>
                      <strong id="stat-embedding">-</strong>
                    </div>
                    <div class="stat">
                      <small>Chat model</small>
                      <strong id="stat-chat">-</strong>
                    </div>
                  </div>
                  <div class="row">
                    <button id="reset-button" class="danger">Reset index</button>
                  </div>
                  <div id="reset-status" class="status"></div>
                </div>

                <div class="card">
                  <h2>API</h2>
                  <p>Endpoints available from this server:</p>
                  <ul>
                    <li><code>GET /api/health</code></li>
                    <li><code>GET /api/stats</code></li>
                    <li><code>POST /api/index</code></li>
                    <li><code>POST /api/ask</code></li>
                    <li><code>POST /api/reset</code></li>
                  </ul>
                  <p>You can also use the generated FastAPI docs at <code>/docs</code>.</p>
                </div>
              </div>
            </section>

            <div class="footer">
              The UI uses the same agent implementation as the CLI.
            </div>
          </div>

          <script>
            const els = {
              backendBadge: document.getElementById("badge-backend"),
              modelBadge: document.getElementById("badge-model"),
              indexButton: document.getElementById("index-button"),
              refreshButton: document.getElementById("refresh-button"),
              askButton: document.getElementById("ask-button"),
              resetButton: document.getElementById("reset-button"),
              indexPath: document.getElementById("index-path"),
              question: document.getElementById("question"),
              topK: document.getElementById("top-k"),
              statBackend: document.getElementById("stat-backend"),
              statDocuments: document.getElementById("stat-documents"),
              statEmbedding: document.getElementById("stat-embedding"),
              statChat: document.getElementById("stat-chat"),
              indexStatus: document.getElementById("index-status"),
              askStatus: document.getElementById("ask-status"),
              resetStatus: document.getElementById("reset-status"),
              answer: document.getElementById("answer"),
              sources: document.getElementById("sources"),
            };

            function setStatus(element, message, tone = "") {
              element.textContent = message;
              element.className = tone ? `status ${tone}` : "status";
            }

            function setBusy(button, busy, label) {
              if (!button.dataset.originalLabel) {
                button.dataset.originalLabel = button.textContent;
              }
              button.disabled = busy;
              button.textContent = busy ? label : button.dataset.originalLabel;
            }

            async function requestJson(url, options = {}) {
              const response = await fetch(url, {
                ...options,
                headers: {
                  Accept: "application/json",
                  "Content-Type": "application/json",
                  ...(options.headers || {}),
                },
              });

              const bodyText = await response.text();
              let payload = {};
              if (bodyText) {
                try {
                  payload = JSON.parse(bodyText);
                } catch {
                  payload = { detail: bodyText };
                }
              }

              if (!response.ok) {
                const detail = payload.detail || payload.message || response.statusText;
                throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
              }

              return payload;
            }

            function renderStats(stats) {
              els.statBackend.textContent = stats.backend ?? "-";
              els.statDocuments.textContent = String(stats.documents ?? "-");
              els.statEmbedding.textContent = stats.embedding_model ?? "-";
              els.statChat.textContent = stats.chat_model ?? "-";
              els.backendBadge.textContent = `backend: ${stats.backend ?? "-"}`;
              els.modelBadge.textContent = `chat: ${stats.chat_model ?? "-"}`;
            }

            function renderAnswer(answer) {
              els.answer.hidden = false;
              els.answer.textContent = answer.response || "";
              els.sources.innerHTML = "";

              const hits = Array.isArray(answer.hits) ? answer.hits : [];
              if (!hits.length) {
                const note = document.createElement("div");
                note.className = "status";
                note.textContent = "No sources were returned.";
                els.sources.appendChild(note);
                return;
              }

              for (const hit of hits) {
                const card = document.createElement("div");
                card.className = "source";

                const meta = document.createElement("div");
                meta.className = "source-meta";

                const citation = document.createElement("span");
                citation.textContent = hit.citation;

                const score = document.createElement("span");
                score.textContent = `score ${Number(hit.score).toFixed(3)}`;

                meta.appendChild(citation);
                meta.appendChild(score);

                const text = document.createElement("p");
                const snippet = (hit.text || "").trim();
                text.textContent = snippet.length > 360 ? `${snippet.slice(0, 360)}...` : snippet;

                const path = document.createElement("p");
                path.style.marginTop = "10px";
                path.style.color = "var(--muted)";
                path.style.fontSize = "0.88rem";
                path.textContent = hit.source_path;

                card.appendChild(meta);
                card.appendChild(text);
                card.appendChild(path);
                els.sources.appendChild(card);
              }
            }

            async function refreshStats() {
              const stats = await requestJson("/api/stats");
              renderStats(stats);
              setStatus(els.indexStatus, "Stats refreshed.");
            }

            async function indexDocuments() {
              const path = els.indexPath.value.trim();
              if (!path) {
                setStatus(els.indexStatus, "Enter a folder or file path first.", "error");
                return;
              }

              setBusy(els.indexButton, true, "Indexing...");
              setStatus(els.indexStatus, "Indexing documents...");
              try {
                const result = await requestJson("/api/index", {
                  method: "POST",
                  body: JSON.stringify({ path }),
                });
                setStatus(
                  els.indexStatus,
                  `Indexed ${result.files_indexed}/${result.files_processed} files into ${result.chunks_indexed} chunks.`
                );
                if (result.skipped_files && result.skipped_files.length) {
                  setStatus(
                    els.indexStatus,
                    `${result.files_indexed}/${result.files_processed} files indexed. Skipped: ${result.skipped_files.join(", ")}`
                  );
                }
                await refreshStats();
              } catch (error) {
                setStatus(els.indexStatus, error.message, "error");
              } finally {
                setBusy(els.indexButton, false, "Index");
              }
            }

            async function askQuestion() {
              const question = els.question.value.trim();
              if (!question) {
                setStatus(els.askStatus, "Enter a question first.", "error");
                return;
              }

              const topKRaw = els.topK.value.trim();
              const payload = { question };
              if (topKRaw) {
                payload.top_k = Number(topKRaw);
              }

              setBusy(els.askButton, true, "Thinking...");
              setStatus(els.askStatus, "Thinking...");
              try {
                const answer = await requestJson("/api/ask", {
                  method: "POST",
                  body: JSON.stringify(payload),
                });
                setStatus(els.askStatus, `Answered with ${answer.model_name}.`);
                renderAnswer(answer);
              } catch (error) {
                setStatus(els.askStatus, error.message, "error");
              } finally {
                setBusy(els.askButton, false, "Ask");
              }
            }

            async function resetIndex() {
              setBusy(els.resetButton, true, "Resetting...");
              setStatus(els.resetStatus, "Resetting index...");
              try {
                const result = await requestJson("/api/reset", { method: "POST" });
                setStatus(els.resetStatus, result.message);
                els.sources.innerHTML = "";
                els.answer.hidden = true;
                els.answer.textContent = "";
                await refreshStats();
              } catch (error) {
                setStatus(els.resetStatus, error.message, "error");
              } finally {
                setBusy(els.resetButton, false, "Reset index");
              }
            }

            els.indexButton.addEventListener("click", indexDocuments);
            els.refreshButton.addEventListener("click", refreshStats);
            els.askButton.addEventListener("click", askQuestion);
            els.resetButton.addEventListener("click", resetIndex);

            els.question.addEventListener("keydown", (event) => {
              if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
                askQuestion();
              }
            });

            refreshStats().catch((error) => {
              setStatus(els.indexStatus, error.message, "error");
            });
          </script>
        </body>
        </html>
        """
    ).strip()


def _get_agent(request: Request) -> LocalRAGAgent:
    agent = getattr(request.app.state, "agent", None)
    if agent is None:
        raise RuntimeError("Application agent is not configured")
    return agent


def _hit_to_response(hit: SearchHit) -> SearchHitResponse:
    return SearchHitResponse(
        citation=hit.citation,
        score=hit.score,
        source_path=hit.chunk.source_path,
        chunk_index=hit.chunk.chunk_index,
        text=hit.chunk.text,
        metadata=hit.chunk.metadata,
    )


def _answer_to_response(answer: Answer) -> AskResponse:
    return AskResponse(
        question=answer.question,
        response=answer.response,
        model_name=answer.model_name,
        hits=[_hit_to_response(hit) for hit in answer.hits],
    )


def create_app(settings: Settings | None = None, agent: LocalRAGAgent | None = None) -> FastAPI:
    resolved_settings = resolve_settings(settings or getattr(agent, "settings", None))
    resolved_agent = agent or create_agent(resolved_settings)

    app = FastAPI(
        title="Local RAG Agent",
        version="0.1.0",
        description="FastAPI interface for the local RAG agent.",
    )
    app.state.settings = resolved_settings
    app.state.agent = resolved_agent

    @app.get("/", response_class=HTMLResponse)
    def home() -> HTMLResponse:
        return HTMLResponse(content=_render_homepage())

    @app.get("/api/health", response_model=MessageResponse)
    def health() -> MessageResponse:
        return MessageResponse(message="ok")

    @app.get("/api/stats", response_model=StatsResponse)
    def stats(agent: LocalRAGAgent = Depends(_get_agent)) -> StatsResponse:
        return StatsResponse.model_validate(agent.stats())

    @app.post("/api/index", response_model=IndexResponse)
    def index_documents(
        payload: IndexRequest,
        agent: LocalRAGAgent = Depends(_get_agent),
    ) -> IndexResponse:
        try:
            result = agent.ingest_path(Path(payload.path))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return IndexResponse(
            path=payload.path,
            files_processed=result.files_processed,
            files_indexed=result.files_indexed,
            chunks_indexed=result.chunks_indexed,
            skipped_files=result.skipped_files,
        )

    @app.post("/api/ask", response_model=AskResponse)
    def ask_question(
        payload: AskRequest,
        agent: LocalRAGAgent = Depends(_get_agent),
    ) -> AskResponse:
        try:
            answer = agent.ask(payload.question, top_k=payload.top_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _answer_to_response(answer)

    @app.post("/api/reset", response_model=MessageResponse)
    def reset_index(agent: LocalRAGAgent = Depends(_get_agent)) -> MessageResponse:
        agent.reset_index()
        return MessageResponse(message="Index cleared.")

    return app


def serve(
    settings: Settings | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    log_level: str = "info",
) -> None:
    app = create_app(settings)
    uvicorn.run(app, host=host, port=port, log_level=log_level)


def _build_parser() -> ArgumentParser:
    parser = ArgumentParser(prog="lrag-web", description="Local RAG Agent web server")
    parser.add_argument("--data-dir", type=Path, help="Override RAG_DATA_DIR")
    parser.add_argument("--sqlite-path", type=Path, help="Override RAG_SQLITE_PATH")
    parser.add_argument("--vector-backend", choices=["sqlite", "qdrant"], help="Override backend")
    parser.add_argument("--use-ollama", action="store_true", help="Force Ollama-backed providers")
    parser.add_argument(
        "--no-ollama",
        action="store_true",
        help="Force offline hashing embeddings and extractive answers",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    parser.add_argument("--log-level", default="info", help="Uvicorn log level")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = resolve_settings(
        data_dir=args.data_dir,
        sqlite_path=args.sqlite_path,
        vector_backend=args.vector_backend,
        use_ollama=None if not args.use_ollama and not args.no_ollama else args.use_ollama,
    )
    if args.no_ollama:
        settings = resolve_settings(settings, use_ollama=False)
    serve(settings, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
