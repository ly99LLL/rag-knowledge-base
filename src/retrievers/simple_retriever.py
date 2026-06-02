from __future__ import annotations
"""Simple top-k similarity retriever — thin wrapper around the store."""

from typing import Any

from .base import BaseRetriever
from ..core.document import Chunk
from ..core.registry import Registry
from ..stores.chroma_store import ChromaStore


@Registry.register_retriever("simple")
class SimpleRetriever(BaseRetriever):
    """Retrieve the top-k most similar chunks from the store."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        store_config = config.get("store_config", {})
        self._store = ChromaStore(store_config or {
            "persist_dir": "./data/vectors",
            "collection_name": "knowledge_base",
        })

    def retrieve(self, query_embedding: list[float], top_k: int = 5) -> list[Chunk]:
        return self._store.search(query_embedding, top_k=top_k)
