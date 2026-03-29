"""Local RAG Agent package."""

from .config import Settings, load_settings
from .service import LocalRAGAgent, create_agent

__all__ = ["LocalRAGAgent", "Settings", "create_agent", "load_settings"]

__version__ = "0.1.0"

