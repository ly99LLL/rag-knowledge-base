from __future__ import annotations
"""Abstract vector-store interface."""

from abc import ABC, abstractmethod
from typing import Any, List

from ..core.document import Chunk


class BaseStore(ABC):
    """Store and search document chunks by embedding vector.

    Subclass and decorate with @Registry.register_store("name").
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    @abstractmethod
    def add(self, chunks: list[Chunk]) -> None:
        """Add chunks (with their embeddings) to the store."""
        ...

    @abstractmethod
    def search(self, query_embedding: list[float], top_k: int = 5) -> list[Chunk]:
        """Return the top-k most similar chunks."""
        ...

    @abstractmethod
    def clear(self) -> None:
        """Remove all chunks from the store."""
        ...

    def persist(self) -> None:
        """Persist store to disk (no-op for in-memory stores)."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Return the number of stored chunks."""
        ...
