from __future__ import annotations

import argparse
from pathlib import Path
import sys
import textwrap

from .config import Settings, load_settings, resolve_settings
from .service import LocalRAGAgent, create_agent


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lrag", description="Local RAG Agent CLI")
    parser.add_argument("--data-dir", type=Path, help="Override RAG_DATA_DIR")
    parser.add_argument("--sqlite-path", type=Path, help="Override RAG_SQLITE_PATH")
    parser.add_argument("--vector-backend", choices=["sqlite", "qdrant"], help="Override backend")
    parser.add_argument("--use-ollama", action="store_true", help="Force Ollama-backed providers")
    parser.add_argument(
        "--no-ollama",
        action="store_true",
        help="Force offline hashing embeddings and extractive answers",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index a file or directory")
    index_parser.add_argument("path", type=Path, help="File or directory to index")

    ask_parser = subparsers.add_parser("ask", help="Ask a question against the current index")
    ask_parser.add_argument("question", nargs="+", help="Question to ask")
    ask_parser.add_argument("--top-k", type=int, default=None, help="Override retrieval depth")

    subparsers.add_parser("chat", help="Open an interactive chat session")
    subparsers.add_parser("stats", help="Show index statistics")
    subparsers.add_parser("reset", help="Delete all indexed chunks")

    web_parser = subparsers.add_parser("web", help="Run the FastAPI web app")
    web_parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    web_parser.add_argument("--port", type=int, default=8000, help="Bind port")
    web_parser.add_argument("--log-level", default="info", help="Uvicorn log level")

    return parser


def _settings_from_args(args: argparse.Namespace) -> Settings:
    settings = load_settings()
    return resolve_settings(
        settings,
        data_dir=args.data_dir,
        sqlite_path=args.sqlite_path,
        vector_backend=args.vector_backend,
        use_ollama=None if not args.use_ollama and not args.no_ollama else args.use_ollama,
    )


def _print_answer(agent: LocalRAGAgent, question: str, top_k: int | None = None) -> None:
    answer = agent.ask(question, top_k=top_k)
    print()
    print(textwrap.fill(answer.response, width=100))
    if answer.hits:
        print()
        print("Sources:")
        for index, hit in enumerate(answer.hits, start=1):
            print(f"  {index}. {hit.citation}  score={hit.score:.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = _settings_from_args(args)
    agent = create_agent(settings)

    if args.command == "index":
        result = agent.ingest_path(args.path)
        print(
            f"Indexed {result.files_indexed}/{result.files_processed} files "
            f"into {result.chunks_indexed} chunks."
        )
        if result.skipped_files:
            print("Skipped:")
            for item in result.skipped_files:
                print(f"  - {item}")
        return 0

    if args.command == "ask":
        question = " ".join(args.question).strip()
        _print_answer(agent, question, top_k=args.top_k)
        return 0

    if args.command == "chat":
        print("Interactive chat. Type 'exit' or 'quit' to stop.")
        while True:
            try:
                question = input("\n> ").strip()
            except EOFError:
                break
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                continue
            _print_answer(agent, question)
        return 0

    if args.command == "stats":
        stats = agent.stats()
        for key, value in stats.items():
            print(f"{key}: {value}")
        return 0

    if args.command == "reset":
        agent.reset_index()
        print("Index cleared.")
        return 0

    if args.command == "web":
        from .web import serve

        serve(settings, host=args.host, port=args.port, log_level=args.log_level)
        return 0

    parser.error("Unknown command")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
