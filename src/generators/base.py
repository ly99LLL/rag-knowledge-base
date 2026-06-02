from __future__ import annotations
"""Abstract generator (LLM) interface."""

from abc import ABC, abstractmethod
from typing import Any, List

from ..core.document import Chunk


class BaseGenerator(ABC):
    """Generate an answer given a query and retrieved chunks.

    Subclass and decorate with @Registry.register_generator("name").
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    @abstractmethod
    def generate(self, query: str, chunks: list[Chunk]) -> str:
        """Generate an answer based on the query and retrieved chunks."""
        ...
