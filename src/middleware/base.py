from __future__ import annotations
"""Abstract middleware interface."""

from abc import ABC, abstractmethod
from typing import Any, List

from ..core.document import Chunk, Document


class BaseMiddleware(ABC):
    """Hook into the ingest and query pipelines.

    Subclass and decorate with @Registry.register_middleware("name").

    All hooks are optional — override only what you need.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    # ── ingest hooks ─────────────────────────────────────────────

    def before_load(self, source_path: str) -> str:
        """Called before a loader runs.  Return (possibly modified) path."""
        return source_path

    def after_load(self, documents: list[Document]) -> list[Document]:
        """Called after loading.  Return (possibly modified) documents."""
        return documents

    def after_chunk(self, chunks: list[Chunk]) -> list[Chunk]:
        """Called after chunking.  Return (possibly modified) chunks."""
        return chunks

    # ── query hooks ──────────────────────────────────────────────

    def before_query(self, question: str) -> str:
        """Called before query embedding.  Return (possibly modified) question."""
        return question

    def after_retrieve(self, chunks: list[Chunk]) -> list[Chunk]:
        """Called after retrieval.  Return (possibly filtered/re-ranked) chunks."""
        return chunks

    def after_generate(self, answer: str) -> str:
        """Called after generation.  Return (possibly modified) answer."""
        return answer
