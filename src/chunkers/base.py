from __future__ import annotations
"""Abstract chunker interface."""

from abc import ABC, abstractmethod
from typing import Any, List

from ..core.document import Chunk, Document


class BaseChunker(ABC):
    """Split documents into smaller Chunks.

    Subclass and decorate with @Registry.register_chunker("name").
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    @abstractmethod
    def chunk(self, document: Document) -> list[Chunk]:
        """Split *document* into chunks."""
        ...
