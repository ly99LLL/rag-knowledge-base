from __future__ import annotations
"""Document and Chunk data models."""

from dataclasses import dataclass, field
from typing import Any, List, Optional
from uuid import uuid4


@dataclass
class Document:
    """Represents a loaded document before chunking."""

    content: str
    source_path: str
    metadata: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self):
        if "source" not in self.metadata:
            self.metadata["source"] = self.source_path


@dataclass
class Chunk:
    """A chunk of a document, ready for embedding and storage."""

    document_id: str
    content: str
    index: int
    metadata: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid4().hex)
    embedding: Optional[List[float]] = None
