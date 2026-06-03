"""CLI entry-point — Rich-based terminal interface.

Commands:
    python -m src.cli.main ingest [path]    Ingest documents
    python -m src.cli.main query "question"  One-shot Q&A
    python -m src.cli.main interactive       Interactive chat mode
    python -m src.cli.main list              List available plugins
    python -m src.cli.main clear             Clear the knowledge base
    python -m src.cli.main stats             Show knowledge base stats
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# ── Bootstrap: import all plugin modules so they self-register ─────────
# Each import triggers the @Registry.register_* decorators.
import src.loaders.text_loader          # noqa: F401
import src.loaders.directory_loader     # noqa: F401
import src.loaders.pdf_loader           # noqa: F401
import src.chunkers.recursive_chunker    # noqa: F401
import src.chunkers.markdown_chunker     # noqa: F401
import src.embeddings.bge_embedder       # noqa: F401
import src.stores.chroma_store           # noqa: F401
import src.retrievers.simple_retriever   # noqa: F401
import src.retrievers.hybrid_retriever   # noqa: F401
import src.generators.deepseek_generator # noqa: F401
import src.middleware.pii_anonymizer     # noqa: F401
import src.middleware.text_cleaner       # noqa: F401
# ───────────────────────────────────────────────────────────────────────

from src.core.config import Config
from src.core.pipeline import Pipeline
from src.core.registry import Registry

# ── CLI ────────────────────────────────────────────────────────────────


def main():
    """Dispatch CLI command."""
    args = sys.argv[1:]

    if not args:
        _print_usage()
        return

    cmd = args[0].lower()

    if cmd in ("-h", "--help", "help"):
        _print_usage()
    elif cmd == "ingest":
        _cmd_ingest(args[1:])
    elif cmd == "query":
        _cmd_query(args[1:])
    elif cmd == "interactive":
        _cmd_interactive()
    elif cmd == "list":
        _cmd_list()
    elif cmd == "clear":
        _cmd_clear()
    elif cmd == "stats":
        _cmd_stats()
    else:
        print(f"Unknown command: {cmd}")
        _print_usage()


# ── command handlers ───────────────────────────────────────────────────


def _cmd_ingest(args: list[str]):
    """Ingest documents into the knowledge base."""
    config_path = _find_config()
    cfg = Config.from_yaml(config_path)

    source = args[0] if args else None
    pipeline = Pipeline(cfg)

    print(f"📥 Ingesting {'from ' + source if source else 'configured directory'}...")
    count = pipeline.ingest(source)
    print(f"✅ Done — {count} chunks stored.")


def _cmd_query(args: list[str]):
    """Run a single query."""
    if not args:
        print("Please provide a question. Usage: query \"your question\"")
        return

    question = " ".join(args)
    config_path = _find_config()
    cfg = Config.from_yaml(config_path)
    pipeline = Pipeline(cfg)

    print(f"🔍 Searching knowledge base...")
    answer = pipeline.query(question)
    print(f"\n{answer}")


def _cmd_interactive():
    """Interactive Q&A loop."""
    try:
        from rich.console import Console
        from rich.markdown import Markdown
    except ImportError:
        print("⚠️ 'rich' package required for interactive mode. pip install rich")
        _fallback_interactive()
        return

    console = Console()
    config_path = _find_config()
    cfg = Config.from_yaml(config_path)
    pipeline = Pipeline(cfg)

    console.print()
    console.print("📚 [bold]RAG Knowledge Base — Interactive Mode[/bold]", style="green")
    console.print("Type [italic]'quit'[/italic] or [italic]'exit'[/italic] to leave, [italic]'stats'[/italic] for KB info.")
    console.print(f"Generator: [bold]{cfg.get('pipeline.query.generator', '?')}[/bold]")
    console.print()

    while True:
        try:
            question = console.input("[bold cyan]You:[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n👋 Goodbye!")
            break

        if not question:
            continue

        if question.lower() in ("quit", "exit", "q"):
            console.print("👋 Goodbye!")
            break

        if question.lower() == "stats":
            _cmd_stats()
            continue

        if question.lower() == "sources":
            _print_sources(pipeline, cfg)
            continue

        with console.status("[bold yellow]Thinking...[/bold yellow]"):
            answer = pipeline.query(question)

        console.print()
        console.print("[bold]Answer:[/bold]")
        console.print(Markdown(answer))
        console.print()


def _fallback_interactive():
    """Simple interactive mode without Rich."""
    config_path = _find_config()
    cfg = Config.from_yaml(config_path)
    pipeline = Pipeline(cfg)

    print("\n📚 RAG Knowledge Base — Interactive Mode")
    print("Type 'quit' to leave.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("👋 Goodbye!")
            break

        print("Thinking...")
        answer = pipeline.query(question)
        print(f"\nAnswer:\n{answer}\n")


def _cmd_list():
    """List all registered plugins."""
    print("\n📋 Registered Plugins\n")
    _print_section("Loaders", Registry.list_loaders())
    _print_section("Chunkers", Registry.list_chunkers())
    _print_section("Embedders", Registry.list_embedders())
    _print_section("Stores", Registry.list_stores())
    _print_section("Retrievers", Registry.list_retrievers())
    _print_section("Generators", Registry.list_generators())
    _print_section("Middleware", Registry.list_middleware())


def _cmd_clear():
    """Clear the knowledge base."""
    config_path = _find_config()
    cfg = Config.from_yaml(config_path)

    from src.stores.chroma_store import ChromaStore
    store_cfg = cfg.get_component_config("stores", "chroma")
    store = ChromaStore(store_cfg)

    answer = input(f"⚠️  Delete all {store.count()} chunks? [y/N] ")
    if answer.lower() in ("y", "yes"):
        store.clear()
        print("✅ Knowledge base cleared.")
    else:
        print("Cancelled.")


def _cmd_stats():
    """Show knowledge base stats."""
    config_path = _find_config()
    cfg = Config.from_yaml(config_path)

    from src.stores.chroma_store import ChromaStore
    store_cfg = cfg.get_component_config("stores", "chroma")
    store = ChromaStore(store_cfg)

    print(f"\n📊 Knowledge Base Stats")
    print(f"   Collection: {store_cfg.get('collection_name', '?')}")
    print(f"   Chunks:     {store.count()}")
    print(f"   Store:      {store_cfg.get('persist_dir', '?')}")
    print(f"   Embedder:   {cfg.get('pipeline.ingest.embedder', '?')}")
    print(f"   Generator:  {cfg.get('pipeline.query.generator', '?')}")
    print(f"   PII filter: {'on' if cfg.is_pii_enabled() else 'off'}")
    print()


def _print_sources(pipeline: Pipeline, cfg):
    """Show the source documents for the last answer."""
    print("Use a query first to see sources. (Sources are embedded in the answer.)")


# ── helpers ────────────────────────────────────────────────────────────


def _find_config() -> str:
    """Find config.yaml — check cwd, then package root."""
    cwd = Path.cwd() / "config.yaml"
    if cwd.exists():
        return str(cwd)

    # Walk up to find project root
    for parent in Path(__file__).parents:
        candidate = parent / "config.yaml"
        if candidate.exists():
            return str(candidate)

    return "config.yaml"  # Will use defaults if missing


def _print_usage():
    print("""
📚 RAG Knowledge Base — CLI

Usage:
  python -m src.cli.main ingest [path]      Ingest documents into the KB
  python -m src.cli.main query "question"    Ask a question
  python -m src.cli.main interactive         Start interactive Q&A mode
  python -m src.cli.main list                List available plugins
  python -m src.cli.main clear               Clear the knowledge base
  python -m src.cli.main stats               Show KB statistics
""")


def _print_section(title: str, items: list[str]):
    print(f"  {title}: {', '.join(items) if items else '(none)'}")


if __name__ == "__main__":
    main()
