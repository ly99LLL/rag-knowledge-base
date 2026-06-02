from __future__ import annotations
"""Abstract retriever interface."""

from abc import ABC, abstractmethod
from typing import Any, List

from ..core.document import Chunk


class BaseRetriever(ABC):
    """Retrieve relevant chunks for a query vector.

    This wraps a store and can add re-ranking, hybrid search, etc.

    Subclass and decorate with @Registry.register_retriever("name").
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    @abstractmethod
    def retrieve(self, query_embedding: list[float], top_k: int = 5) -> list[Chunk]:
        """Return the top-k most relevant chunks."""
        ...
