from __future__ import annotations
"""Load PDF files via PyPDF2."""

import logging
from pathlib import Path
from typing import Any

from .base import BaseLoader
from ..core.document import Document
from ..core.registry import Registry

logger = logging.getLogger(__name__)


@Registry.register_loader("pdf")
class PDFLoader(BaseLoader):
    """Load a single PDF file, extracting text from all pages."""

    def load(self) -> list[Document]:
        path = Path(self.config.get("source_path", ""))

        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        try:
            from PyPDF2 import PdfReader
        except ImportError:
            raise ImportError(
                "PyPDF2 is required for PDF support. Install with: pip install PyPDF2"
            )

        reader = PdfReader(str(path))
        pages: list[str] = []

        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                pages.append(text.strip())

        full_text = "\n\n".join(pages)

        if not full_text.strip():
            logger.warning("PDF appears to contain no extractable text: %s", path)

        doc = Document(
            content=full_text,
            source_path=str(path.resolve()),
            metadata={
                "source": str(path.resolve()),
                "file_name": path.name,
                "file_type": "pdf",
                "page_count": len(reader.pages),
            },
        )
        return [doc]
