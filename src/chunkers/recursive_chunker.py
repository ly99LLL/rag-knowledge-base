from __future__ import annotations
"""Recursive character splitter — a langchain-inspired chunking strategy.

Splits text by trying a sequence of separators (paragraph → sentence → word)
until each chunk fits within chunk_size.
"""

from typing import Any

from .base import BaseChunker
from ..core.document import Chunk, Document
from ..core.registry import Registry


@Registry.register_chunker("recursive")
class RecursiveChunker(BaseChunker):
    """Recursively split text on the most semantic boundary that fits."""

    # Ordered from highest semantic value → lowest
    _SEPARATORS = [
        "\n\n",    # paragraph
        "\n",      # line break
        "。",      # Chinese period
        "；",      # Chinese semicolon
        "，",      # Chinese comma
        ". ",      # English sentence
        "; ",      # English clause
        ", ",      # English phrase
        " ",       # word boundary
        "",        # character-level
    ]

    def chunk(self, document: Document) -> list[Chunk]:
        chunk_size = int(self.config.get("chunk_size", 500))
        chunk_overlap = int(self.config.get("chunk_overlap", 50))

        raw = self._split_recursive(document.content, chunk_size)
        chunks = self._merge_with_overlap(raw, chunk_size, chunk_overlap)

        return [
            Chunk(
                document_id=document.id,
                content=text,
                index=i,
                metadata={
                    **document.metadata,
                    "chunk_index": i,
                    "chunk_count": len(chunks),
                },
            )
            for i, text in enumerate(chunks)
        ]

    # ── internals ──────────────────────────────────────────────────

    def _split_recursive(self, text: str, chunk_size: int) -> list[str]:
        """Recursively split *text* using the separator hierarchy."""
        if len(text) <= chunk_size:
            return [text] if text.strip() else []

        for sep in self._SEPARATORS:
            if sep == "":
                # Character-level split — last resort
                return [
                    text[i : i + chunk_size]
                    for i in range(0, len(text), chunk_size)
                ]

            parts = text.split(sep)
            if len(parts) == 1:
                continue  # separator not found, try next

            result: list[str] = []
            for part in parts:
                result.extend(self._split_recursive(part, chunk_size))
            return result

        return [text]

    @staticmethod
    def _merge_with_overlap(
        fragments: list[str], chunk_size: int, overlap: int
    ) -> list[str]:
        """Merge short fragments and add sliding-window overlap."""
        if not fragments:
            return []

        merged: list[str] = []
        current = ""

        for frag in fragments:
            if len(current) + len(frag) <= chunk_size:
                current = (current + "\n" + frag).strip() if current else frag
            else:
                if current:
                    merged.append(current)
                current = frag

        if current:
            merged.append(current)

        # If we only have one chunk (or few large ones), return as-is
        if len(merged) <= 1:
            return merged

        # Add overlap between consecutive chunks
        overlapped: list[str] = []
        for i, chunk in enumerate(merged):
            if i > 0:
                prev = merged[i - 1]
                # Take the last *overlap* chars from the previous chunk as prefix
                prefix = prev[-overlap:] if len(prev) > overlap else prev
                chunk = prefix + "\n" + chunk
            overlapped.append(chunk)

        return overlapped
