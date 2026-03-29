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
    template_path = Path(__file__).parent / "templates" / "index.html"
    try:
        return template_path.read_text(encoding="utf-8")
    except Exception as exc:
        return f"Error loading template: {exc}"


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
