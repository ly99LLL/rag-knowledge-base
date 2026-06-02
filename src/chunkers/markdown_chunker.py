from __future__ import annotations
"""Split on markdown headings (# ## ### ...) to preserve section semantics."""

from typing import Any

from .base import BaseChunker
from ..core.document import Chunk, Document
from ..core.registry import Registry


@Registry.register_chunker("markdown")
class MarkdownChunker(BaseChunker):
    """Chunk a markdown document by its heading structure.

    Each section (heading + body) becomes a chunk.  Sections that are too
    small are merged with neighbours.
    """

    def chunk(self, document: Document) -> list[Chunk]:
        min_size = int(self.config.get("min_chunk_size", 100))

        sections = self._split_by_heading(document.content)
        merged = self._merge_short(sections, min_size)

        return [
            Chunk(
                document_id=document.id,
                content=text,
                index=i,
                metadata={
                    **document.metadata,
                    "chunk_index": i,
                    "chunk_count": len(merged),
                },
            )
            for i, text in enumerate(merged)
        ]

    @staticmethod
    def _split_by_heading(text: str) -> list[str]:
        """Split *text* on markdown ATX headings (lines starting with #)."""
        import re

        # Match lines that start with 1-6 # followed by a space
        heading_pat = re.compile(r"^(#{1,6}\s)", re.MULTILINE)

        # Find all heading positions
        positions = [m.start() for m in heading_pat.finditer(text)]

        if not positions:
            return [text] if text.strip() else []

        sections: list[str] = []
        for i, start in enumerate(positions):
            end = positions[i + 1] if i + 1 < len(positions) else len(text)
            section = text[start:end].strip()
            if section:
                sections.append(section)

        # Include text before the first heading
        if positions[0] > 0:
            prefix = text[: positions[0]].strip()
            if prefix:
                sections.insert(0, prefix)

        return sections

    @staticmethod
    def _merge_short(sections: list[str], min_size: int) -> list[str]:
        """Merge sections shorter than *min_size* with the next section."""
        if not sections:
            return []

        merged: list[str] = []
        buffer = ""

        for section in sections:
            if buffer:
                buffer = buffer + "\n\n" + section
            else:
                buffer = section

            if len(buffer) >= min_size:
                merged.append(buffer)
                buffer = ""

        if buffer:
            if merged:
                merged[-1] = merged[-1] + "\n\n" + buffer
            else:
                merged.append(buffer)

        return merged
