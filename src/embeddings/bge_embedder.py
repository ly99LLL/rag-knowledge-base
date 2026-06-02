from __future__ import annotations
"""BGE (BAAI General Embedding) embedder for Chinese text.

Uses BAAI/bge-small-zh-v1.5 — a 512-dim model optimized for Chinese.
Runs locally, no API calls, no cost.
"""

from typing import Any

from .base import BaseEmbedder
from ..core.registry import Registry


@Registry.register_embedder("bge")
class BGEEmbedder(BaseEmbedder):
    """Local Chinese-optimized embeddings via sentence-transformers."""

    _instance: "BGEEmbedder | None" = None
    _model = None

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        model_name = config.get("model_name", "BAAI/bge-small-zh-v1.5")
        device = config.get("device", "cpu")

        # Lazy-load singleton — model is heavy, share across instances
        if BGEEmbedder._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required. "
                    "Install with: pip install sentence-transformers"
                )

            BGEEmbedder._model = SentenceTransformer(model_name, device=device)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        # BGE models benefit from "为这个句子生成表示" prefix for passages
        # But bge-small-zh-v1.5 is fine without it too
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        # For BGE models, queries can use the instruction prefix
        embedding = self._model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()
