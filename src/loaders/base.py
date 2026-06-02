from __future__ import annotations
"""Abstract loader interface."""

from abc import ABC, abstractmethod
from typing import Any, List

from ..core.document import Document


class BaseLoader(ABC):
    """Load documents from a source into Document objects.

    Subclass and decorate with @Registry.register_loader("name").
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    @abstractmethod
    def load(self) -> list[Document]:
        """Load and return documents."""
        ...
