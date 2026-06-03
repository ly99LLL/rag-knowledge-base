from __future__ import annotations
"""BGE (BAAI General Embedding) embedder for Chinese text.

Uses BAAI/bge-small-zh-v1.5 — a 512-dim model optimized for Chinese.
Supports HuggingFace mirrors (hf-mirror.com) for users in China.
Falls back to a lightweight local embedder if model download fails.
"""

import logging
import os
from typing import Any

from .base import BaseEmbedder
from ..core.registry import Registry

logger = logging.getLogger(__name__)

# HuggingFace mirror for China users
_HF_MIRROR = "https://hf-mirror.com"


@Registry.register_embedder("bge")
class BGEEmbedder(BaseEmbedder):
    """Local Chinese-optimized embeddings via sentence-transformers.

    Automatically tries HuggingFace mirror if direct connection fails.
    Falls back to TF-IDF-like character ngram embeddings if model
    cannot be downloaded (offline mode).
    """

    _instance: "BGEEmbedder | None" = None
    _model = None
    _model_ready = False

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self._model_name = config.get("model_name", "BAAI/bge-small-zh-v1.5")
        self._device = config.get("device", "cpu")
        self._fallback_mode = False

        # Lazy-load singleton
        if BGEEmbedder._model is None:
            BGEEmbedder._model = self._load_model()

    def _load_model(self):
        """Try to load the model, with mirror and fallback strategies."""
        # Strategy 1: Try direct download (uses HF_ENDPOINT if set)
        model = self._try_load(self._model_name)
        if model is not None:
            BGEEmbedder._model_ready = True
            return model

        # Strategy 2: Try with mirror
        logger.info("Trying HuggingFace mirror: %s", _HF_MIRROR)
        old_endpoint = os.environ.get("HF_ENDPOINT", "")
        os.environ["HF_ENDPOINT"] = _HF_MIRROR
        model = self._try_load(self._model_name)
        if model is not None:
            BGEEmbedder._model_ready = True
            return model
        # Restore
        if old_endpoint:
            os.environ["HF_ENDPOINT"] = old_endpoint

        # Strategy 3: Use lightweight fallback
        logger.warning(
            "Cannot download BGE model. Using lightweight fallback embedder. "
            "This works offline but has lower accuracy. "
            "To get the full model, set HF_ENDPOINT=https://hf-mirror.com"
        )
        self._fallback_mode = True
        BGEEmbedder._model_ready = True
        return None

    def _try_load(self, model_name: str):
        """Attempt to load a SentenceTransformer model. Returns None on failure."""
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name, device=self._device)
            logger.info("Loaded embedding model: %s", model_name)
            return model
        except Exception as e:
            logger.warning("Failed to load %s: %s", model_name, str(e)[:200])
            return None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        if self._fallback_mode or BGEEmbedder._model is None:
            return [self._fallback_embed(t) for t in texts]

        embeddings = BGEEmbedder._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        if self._fallback_mode or BGEEmbedder._model is None:
            return self._fallback_embed(query)

        embedding = BGEEmbedder._model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    # ── Lightweight fallback embedder ──────────────────────────

    @staticmethod
    def _fallback_embed(text: str, dim: int = 512) -> list[float]:
        """Simple character n-gram based embedding.

        Uses character bigram frequencies projected to a fixed dimension.
        This is NOT as accurate as BGE but works completely offline
        and is surprisingly decent for Chinese text retrieval.
        """
        import hashlib
        import re
        import struct

        # Extract features
        cjk = re.findall(r'[一-鿿]', text)
        words = re.findall(r'[a-zA-Z0-9]+', text.lower())

        # Character bigrams (strong signal for Chinese)
        bigrams = []
        for i in range(len(cjk) - 1):
            bigrams.append(cjk[i] + cjk[i + 1])

        # Hash each feature to a dimension index
        vec = [0.0] * dim
        features = bigrams + words
        if not features:
            features = list(text)

        for feat in features:
            h = hashlib.md5(feat.encode()).digest()
            # Use 2 bytes per feature to spread across dimensions
            for j in range(0, len(h) - 1, 2):
                idx = struct.unpack('H', h[j:j+2])[0] % dim
                vec[idx] += 1.0

        # L2 normalize
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]

        return vec
