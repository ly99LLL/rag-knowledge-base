from __future__ import annotations
"""ChromaDB vector store — local, persistent, zero-config."""

import logging
from pathlib import Path
from typing import Any

from .base import BaseStore
from ..core.document import Chunk
from ..core.registry import Registry

logger = logging.getLogger(__name__)


@Registry.register_store("chroma")
class ChromaStore(BaseStore):
    """ChromaDB-backed vector store.

    Persists to disk automatically.  Embeddings are stored alongside
    metadata so retrieval is a single call.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self._client = None
        self._collection = None

    # ── lazy init ──────────────────────────────────────────────────

    @property
    def collection(self):
        if self._collection is None:
            try:
                import chromadb
            except ImportError:
                raise ImportError(
                    "chromadb is required. Install with: pip install chromadb"
                )

            persist_dir = Path(self.config.get("persist_dir", "./data/vectors"))
            persist_dir.mkdir(parents=True, exist_ok=True)
            collection_name = self.config.get("collection_name", "knowledge_base")

            self._client = chromadb.PersistentClient(path=str(persist_dir))
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.debug(
                "ChromaDB collection %r ready (%d docs)",
                collection_name,
                self._collection.count(),
            )

        return self._collection

    # ── store interface ────────────────────────────────────────────

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return

        ids = [c.id for c in chunks]
        embeddings = [c.embedding for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [{k: str(v) for k, v in c.metadata.items()} for c in chunks]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[Chunk]:
        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
        )

        chunks: list[Chunk] = []
        if results["ids"] and results["ids"][0]:
            for i, chunk_id in enumerate(results["ids"][0]):
                metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                document = results["documents"][0][i] if results["documents"] else ""
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        document_id=metadata.get("document_id", ""),
                        content=document,
                        index=int(metadata.get("chunk_index", i)),
                        metadata=metadata,
                    )
                )

        return chunks

    def clear(self) -> None:
        name = self.config.get("collection_name", "knowledge_base")
        if self._client:
            try:
                self._client.delete_collection(name)
            except Exception:
                pass
            self._collection = None

    def persist(self) -> None:
        # ChromaDB auto-persists; nothing to do
        pass

    def count(self) -> int:
        return self.collection.count()

    def __repr__(self) -> str:
        return f"ChromaStore(collection={self.config.get('collection_name', 'knowledge_base')!r}, count={self.count()})"
