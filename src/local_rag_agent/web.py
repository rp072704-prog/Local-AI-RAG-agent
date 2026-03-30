from __future__ import annotations

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Query
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlmodel import Session, select
import uvicorn

from .config import Settings, resolve_settings
from .models import Answer, SearchHit
from .service import LocalRAGAgent, create_agent
from .database import Project, ChatSession, ChatMessage, init_db


# --- API Models ---

class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1)
    path: str = Field(..., min_length=1)

class ProjectRead(BaseModel):
    id: int
    name: str
    path: str
    created_at: datetime
    last_indexed_at: Optional[datetime]

class SessionCreate(BaseModel):
    project_id: int
    title: Optional[str] = "New Chat"

class SessionRead(BaseModel):
    id: int
    project_id: int
    title: str
    created_at: datetime

class MessageRead(BaseModel):
    id: int
    session_id: int
    role: str
    content: str
    metadata_json: Optional[str]
    created_at: datetime

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)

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
    session_id: int

class StatsResponse(BaseModel):
    backend: str
    documents: int
    embedding_model: str
    chat_model: str

class MessageResponse(BaseModel):
    message: str


# --- Helpers ---

def get_db(request: Request):
    engine = request.app.state.engine
    with Session(engine) as session:
        yield session

def get_agent(request: Request) -> LocalRAGAgent:
    return request.app.state.agent

def hit_to_response(hit: SearchHit) -> SearchHitResponse:
    return SearchHitResponse(
        citation=hit.citation,
        score=hit.score,
        source_path=hit.chunk.source_path,
        chunk_index=hit.chunk.chunk_index,
        text=hit.chunk.text,
        metadata=hit.chunk.metadata,
    )


# --- App Creation ---

def create_app(settings: Settings | None = None, agent: LocalRAGAgent | None = None) -> FastAPI:
    resolved_settings = resolve_settings(settings or getattr(agent, "settings", None))
    resolved_agent = agent or create_agent(resolved_settings)
    
    # Initialize DB
    engine = init_db(resolved_settings.sqlite_path)

    app = FastAPI(
        title="Local RAG Agent API",
        version="0.2.0",
        description="REST API for the fullstack Local RAG Agent.",
    )
    
    app.state.settings = resolved_settings
    app.state.agent = resolved_agent
    app.state.engine = engine

    # Middlewares
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Endpoints ---

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/stats", response_model=StatsResponse)
    def stats(agent: LocalRAGAgent = Depends(get_agent)):
        return StatsResponse.model_validate(agent.stats())

    # Projects
    @app.get("/api/projects", response_model=List[ProjectRead])
    def list_projects(db: Session = Depends(get_db)):
        return db.exec(select(Project)).all()

    @app.post("/api/projects", response_model=ProjectRead)
    def create_project(payload: ProjectCreate, db: Session = Depends(get_db)):
        project = Project(name=payload.name, path=payload.path)
        db.add(project)
        db.commit()
        db.refresh(project)
        return project

    @app.post("/api/projects/{project_id}/index")
    def index_project(project_id: int, db: Session = Depends(get_db), agent: LocalRAGAgent = Depends(get_agent)):
        project = db.get(Project, project_id)
        if not project:
            raise HTTPException(status_code=404, detail="Project not found")
        
        result = agent.ingest_path(Path(project.path))
        project.last_indexed_at = datetime.now(timezone.utc)
        db.add(project)
        db.commit()
        return result

    # Sessions
    @app.get("/api/projects/{project_id}/sessions", response_model=List[SessionRead])
    def list_sessions(project_id: int, db: Session = Depends(get_db)):
        return db.exec(select(ChatSession).where(ChatSession.project_id == project_id)).all()

    @app.post("/api/sessions", response_model=SessionRead)
    def create_session(payload: SessionCreate, db: Session = Depends(get_db)):
        chat_session = ChatSession(project_id=payload.project_id, title=payload.title)
        db.add(chat_session)
        db.commit()
        db.refresh(chat_session)
        return chat_session

    @app.get("/api/sessions/{session_id}/messages", response_model=List[MessageRead])
    def list_messages(session_id: int, db: Session = Depends(get_db)):
        return db.exec(select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.created_at)).all()

    # Chat / Ask
    @app.post("/api/sessions/{session_id}/ask", response_model=AskResponse)
    def ask_in_session(
        session_id: int, 
        payload: AskRequest, 
        db: Session = Depends(get_db), 
        agent: LocalRAGAgent = Depends(get_agent)
    ):
        chat_session = db.get(ChatSession, session_id)
        if not chat_session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # 1. Save user message
        user_msg = ChatMessage(session_id=session_id, role="user", content=payload.question)
        db.add(user_msg)
        
        # 2. Get answer from agent
        try:
            answer = agent.ask(payload.question, top_k=payload.top_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        
        # 3. Save assistant message
        assistant_msg = ChatMessage(
            session_id=session_id, 
            role="assistant", 
            content=answer.response,
            metadata_json=json.dumps([hit_to_response(h).model_dump() for h in answer.hits])
        )
        db.add(assistant_msg)
        db.commit()
        
        return AskResponse(
            question=answer.question,
            response=answer.response,
            model_name=answer.model_name,
            hits=[hit_to_response(h) for h in answer.hits],
            session_id=session_id
        )

    # --- UI ---

    def _render_homepage() -> str:
        template_path = Path(__file__).parent / "templates" / "index.html"
        try:
            return template_path.read_text(encoding="utf-8")
        except Exception as exc:
            return f"Error loading template: {exc}"

    @app.get("/", response_class=HTMLResponse)
    def home() -> HTMLResponse:
        return HTMLResponse(content=_render_homepage())

    # Static files / Frontend (if built)
    frontend_dir = Path(__file__).parent / "static"
    if frontend_dir.exists():
        app.mount("/assets", StaticFiles(directory=frontend_dir / "assets"), name="assets")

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

def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(prog="lrag-web", description="Local RAG Agent web server")
    parser.add_argument("--data-dir", type=Path, help="Override RAG_DATA_DIR")
    parser.add_argument("--sqlite-path", type=Path, help="Override RAG_SQLITE_PATH")
    parser.add_argument("--vector-backend", choices=["sqlite", "qdrant"], help="Override backend")
    parser.add_argument("--use-ollama", action="store_true", help="Force Ollama-backed providers")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    parser.add_argument("--log-level", default="info", help="Uvicorn log level")
    args = parser.parse_args(argv)
    
    settings = resolve_settings(
        data_dir=args.data_dir,
        sqlite_path=args.sqlite_path,
        vector_backend=args.vector_backend,
        use_ollama=args.use_ollama,
    )
    serve(settings, host=args.host, port=args.port, log_level=args.log_level)
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
