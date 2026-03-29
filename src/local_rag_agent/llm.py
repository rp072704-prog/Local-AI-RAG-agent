from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
import urllib.error
import urllib.request
from typing import Protocol, Sequence

from .config import Settings
from .models import SearchHit
from .prompts import SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class ChatModel(Protocol):
    model_name: str

    def answer(self, question: str, context: str, hits: Sequence[SearchHit]) -> str:
        ...


def _request_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict | None = None,
    timeout: float = 30.0,
) -> dict:
    url = f"{base_url.rstrip('/')}{path}"
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8") or "{}"
            return json.loads(body)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach Ollama at {url}: {exc}") from exc


def _first_sentence(text: str) -> str:
    sentence_end = re.search(r"(?<=[.!?])\s+", text)
    if not sentence_end:
        return text.strip()
    return text[: sentence_end.start()].strip()


def _extractive_summary(question: str, hits: Sequence[SearchHit]) -> str:
    if not hits:
        return "I could not find enough indexed context to answer that question."

    _ = {token for token in re.findall(r"[A-Za-z0-9_]+", question.lower()) if len(token) > 2}
    lines = ["I do not have a chat model configured, so here is a concise evidence-based summary:"]
    for hit in hits[:3]:
        snippet = _first_sentence(hit.chunk.text)
        lines.append(f"- [{hit.citation}] {snippet}")
    return "\n".join(lines)


@dataclass(slots=True)
class OllamaChatModel:
    base_url: str
    model_name: str
    timeout_seconds: float = 60.0
    temperature: float = 0.2

    def ping(self) -> bool:
        _request_json(self.base_url, "GET", "/api/tags", timeout=self.timeout_seconds)
        return True

    def answer(self, question: str, context: str, hits: Sequence[SearchHit]) -> str:
        citations = ", ".join(f"[{hit.citation}]" for hit in hits)
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Context:\n{context or 'No context was retrieved.'}\n\n"
            f"Citation labels available: {citations or 'none'}"
        )
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        response = _request_json(self.base_url, "POST", "/api/chat", payload, timeout=self.timeout_seconds)
        message = response.get("message", {})
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("Ollama chat response did not include message content")
        return content.strip()


@dataclass(slots=True)
class FallbackChatModel:
    model_name: str = "extractive-fallback"

    def answer(self, question: str, context: str, hits: Sequence[SearchHit]) -> str:
        return _extractive_summary(question, hits)


def create_chat_model(settings: Settings) -> ChatModel:
    if settings.use_ollama:
        model = OllamaChatModel(
            base_url=settings.ollama_base_url,
            model_name=settings.ollama_chat_model,
        )
        try:
            model.ping()
            logger.info("Using Ollama chat model %s", model.model_name)
            return model
        except Exception as exc:
            if not settings.allow_fallback:
                raise
            logger.warning("Falling back to extractive answers because Ollama is unavailable: %s", exc)
    return FallbackChatModel()

