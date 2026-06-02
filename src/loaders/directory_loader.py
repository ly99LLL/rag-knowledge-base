from __future__ import annotations
"""Recursively walk a directory and load all matching files."""

import logging
from pathlib import Path
from typing import Any

from .base import BaseLoader
from .text_loader import TextLoader
from .pdf_loader import PDFLoader
from ..core.document import Document
from ..core.registry import Registry

logger = logging.getLogger(__name__)

# Map each extension to the loader class that handles it.
# Extend this dict to support more formats.
_LOADER_BY_EXT: dict[str, type[BaseLoader]] = {}


def _register_ext(*extensions: str):
    """Decorator to register loader classes per extension."""

    def dec(cls: type[BaseLoader]) -> type[BaseLoader]:
        for ext in extensions:
            _LOADER_BY_EXT[ext.lower()] = cls
        return cls

    return dec


@_register_ext(".txt", ".md", ".markdown", ".rst", ".org")
class _TextLoaderAdapter(TextLoader):
    """Thin adapter that picks up source_path from config."""

    pass


@_register_ext(".pdf")
class _PDFLoaderAdapter(PDFLoader):
    pass


@Registry.register_loader("directory")
class DirectoryLoader(BaseLoader):
    """Walk a directory and load every file with a known extension."""

    def load(self) -> list[Document]:
        source_dir = Path(self.config.get("source_dir", "./data/documents"))
        recursive = self.config.get("recursive", True)
        extensions = self.config.get(
            "extensions", [".txt", ".md", ".markdown", ".pdf"]
        )

        if not source_dir.exists():
            raise FileNotFoundError(f"Directory not found: {source_dir}")

        # Normalize extensions
        extensions = [
            e if e.startswith(".") else f".{e}" for e in extensions
        ]

        documents: list[Document] = []
        pattern = "**/*" if recursive else "*"

        for file_path in sorted(source_dir.glob(pattern)):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in extensions:
                continue

            try:
                loader_cls = _LOADER_BY_EXT.get(file_path.suffix.lower(), TextLoader)
                loader = loader_cls({"source_path": str(file_path)})
                docs = loader.load()
                documents.extend(docs)
                logger.info("Loaded: %s", file_path)
            except Exception as exc:
                logger.warning("Failed to load %s: %s", file_path, exc)

        logger.info("DirectoryLoader: %d documents from %s", len(documents), source_dir)
        return documents
