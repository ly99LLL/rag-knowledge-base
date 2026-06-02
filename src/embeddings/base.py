from __future__ import annotations
"""Abstract embedder interface."""

from abc import ABC, abstractmethod
from typing import Any, List


class BaseEmbedder(ABC):
    """Convert text to dense vectors.

    Subclass and decorate with @Registry.register_embedder("name").
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts."""
        ...

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        ...
