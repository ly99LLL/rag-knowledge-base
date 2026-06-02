from __future__ import annotations
"""Load a single text file into one Document."""

from pathlib import Path
from typing import Any

from .base import BaseLoader
from ..core.document import Document
from ..core.registry import Registry


@Registry.register_loader("text")
class TextLoader(BaseLoader):
    """Load a single plain-text or markdown file."""

    def load(self) -> list[Document]:
        path = Path(self.config.get("source_path", ""))
        encoding = self.config.get("encoding", "utf-8")

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        content = path.read_text(encoding=encoding)
        doc = Document(
            content=content,
            source_path=str(path.resolve()),
            metadata={
                "source": str(path.resolve()),
                "file_name": path.name,
                "file_type": path.suffix.lstrip("."),
            },
        )
        return [doc]
