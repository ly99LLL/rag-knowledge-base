from __future__ import annotations
"""Clean and normalize document text.

Removes excessive whitespace, normalises line endings, strips control
characters, etc.  Runs during ingest.
"""

import re
from typing import Any

from .base import BaseMiddleware
from ..core.document import Chunk, Document
from ..core.registry import Registry

# Zero-width and invisible characters to strip
_INVISIBLE_CHARS = re.compile(
    "[​‌‍‎‏­⁠﻿]"
)

# Run of 3+ newlines → 2 newlines
_MULTI_NEWLINE = re.compile(r"\n{3,}")

# Run of 3+ spaces (not newlines)
_MULTI_SPACE = re.compile(r" {3,}")

# Control chars except \n \t \r
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


@Registry.register_middleware("text_cleaner")
class TextCleaner(BaseMiddleware):
    """Normalise whitespace and strip junk characters."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self._strip_invisible = config.get("strip_invisible", True)
        self._normalize_whitespace = config.get("normalize_whitespace", True)
        self._strip_control = config.get("strip_control", True)

    # ── ingest hooks ──────────────────────────────────────────────

    def after_load(self, documents: list[Document]) -> list[Document]:
        for doc in documents:
            doc.content = self._clean(doc.content)
        return documents

    def after_chunk(self, chunks: list[Chunk]) -> list[Chunk]:
        for chunk in chunks:
            chunk.content = self._clean(chunk.content)
        return chunks

    # ── internals ────────────────────────────────────────────────

    def _clean(self, text: str) -> str:
        if not text:
            return text

        if self._strip_control:
            text = _CONTROL_CHARS.sub("", text)

        if self._strip_invisible:
            text = _INVISIBLE_CHARS.sub("", text)

        if self._normalize_whitespace:
            # Normalize line endings
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            # Collapse 3+ newlines
            text = _MULTI_NEWLINE.sub("\n\n", text)
            # Collapse 3+ spaces
            text = _MULTI_SPACE.sub("  ", text)
            # Strip trailing whitespace per line
            text = "\n".join(line.rstrip() for line in text.split("\n"))
            # Strip leading/trailing blank lines
            text = text.strip()

        return text
