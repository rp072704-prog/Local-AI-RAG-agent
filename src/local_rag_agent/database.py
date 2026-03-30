from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List
import json

from sqlmodel import Field, Relationship, SQLModel, Session, create_engine, select

class Project(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(index=True)
    path: str = Field(description="Local file or directory path")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_indexed_at: Optional[datetime] = None
    
    sessions: list["ChatSession"] = Relationship(back_populates="project")

class ChatSession(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="project.id")
    title: str = Field(default="New Chat")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    
    project: Project = Relationship(back_populates="sessions")
    messages: list["ChatMessage"] = Relationship(back_populates="session")

class ChatMessage(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: int = Field(foreign_key="chatsession.id")
    role: str = Field(description="user or assistant")
    content: str
    metadata_json: Optional[str] = Field(default=None, description="For citations and sources")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    
    session: ChatSession = Relationship(back_populates="messages")

def get_engine(db_path: Path):
    sqlite_url = f"sqlite:///{db_path}"
    return create_engine(sqlite_url, connect_args={"check_same_thread": False})

def init_db(db_path: Path):
    engine = get_engine(db_path)
    SQLModel.metadata.create_all(engine)
    return engine
