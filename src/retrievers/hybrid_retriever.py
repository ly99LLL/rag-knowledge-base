"""Hybrid Retriever — BM25 + Vector search with RRF fusion.

Combines the precision of keyword matching (BM25) with the semantic
understanding of dense embeddings.  Reciprocal Rank Fusion (RRF)
blends the two result sets into a single ranked list.

Architecture:
    Query ──┬──► BM25 (keyword) ──┐
            │                      ├──► RRF Fusion ──► Ranked Chunks
            └──► Vector (semantic) ─┘

Key design decisions:
    - BM25 catches exact terms (names, dates, technical jargon)
    - Vector catches paraphrases and conceptual matches
    - RRF is parameter-free and robust — no magic weighting needed
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from .base import BaseRetriever
from ..core.document import Chunk
from ..core.registry import Registry

logger = logging.getLogger(__name__)


# ── Chinese-aware tokenizer ───────────────────────────────────────────

# Try jieba for better Chinese tokenization, fall back to character ngrams
try:
    import jieba
    _JIEBA_AVAILABLE = True
except ImportError:
    _JIEBA_AVAILABLE = False


def tokenize_chinese(text: str) -> list[str]:
    """Tokenize Chinese text for BM25 indexing.

    Strategy (priority order):
        1. jieba word segmentation (if available) — best semantic units
        2. Character bigrams + trigrams — fast, no dependency, good recall
        3. Whitespace splitting for English/numbers

    For BM25, we want tokens that are:
        - Meaningful units (words over characters)
        - Overlapping (bigrams ensure partial match)
        - Consistent between index and query time
    """
    tokens: list[str] = []

    # Split into Chinese and non-Chinese segments
    segments = re.split(r'([一-鿿]+)', text)

    for seg in segments:
        if not seg:
            continue
        if re.match(r'[一-鿿]+', seg):
            if _JIEBA_AVAILABLE and len(seg) > 3:
                # jieba word-level + character ngrams for sub-word recall
                words = list(jieba.cut(seg))
                tokens.extend(w for w in words if len(w) > 1)
                # Also add bigrams for fuzzy matching
                chars = list(seg)
                for i in range(len(chars) - 1):
                    tokens.append(chars[i] + chars[i + 1])
            else:
                # Pure character ngrams (unigram + bigram + trigram)
                chars = list(seg)
                tokens.extend(chars)  # unigrams
                for i in range(len(chars) - 1):
                    tokens.append(chars[i] + chars[i + 1])  # bigrams
                for i in range(len(chars) - 2):
                    tokens.append(chars[i] + chars[i + 1] + chars[i + 2])  # trigrams
        else:
            # Non-Chinese: lowercase + whitespace + punctuation-aware
            # Split on word boundaries, keep alphanumeric
            sub_tokens = re.findall(r'[a-zA-Z0-9]+', seg.lower())
            tokens.extend(sub_tokens)

    # Remove very short tokens (noise) and deduplicate while preserving order
    seen = set()
    result = []
    for t in tokens:
        if len(t) >= 2 and t not in seen:
            seen.add(t)
            result.append(t)

    return result if result else list(text)  # fallback: character list


# ── Hybrid Retriever ──────────────────────────────────────────────────

@Registry.register_retriever("hybrid")
class HybridRetriever(BaseRetriever):
    """Retrieve chunks using BM25 + vector search with RRF fusion.

    Usage:
        retriever = HybridRetriever(store, embedder, config)
        chunks = retriever.retrieve(query_vector, top_k=10)
    """

    def __init__(
        self,
        store: Any = None,
        embedder: Any = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(config or {})
        self._store = store
        self._embedder = embedder
        self._bm25: Optional[BM25Okapi] = None
        self._corpus_chunks: list[Chunk] = []
        self._corpus_tokens: list[list[str]] = []

        # RRF parameter
        self._rrf_k = int(self.config.get("rrf_k", 60))

        # Weights (0=all vector, 1=all BM25)
        self._bm25_weight = float(self.config.get("bm25_weight", 0.3))
        self._vector_weight = float(self.config.get("vector_weight", 0.7))

        # How many results from each retriever before fusion
        self._candidate_pool = int(self.config.get("candidate_pool", 50))

    # ── BM25 index management ──────────────────────────────────────

    def build_index(self, chunks: list[Chunk]) -> None:
        """Build (or rebuild) the BM25 index from a list of chunks."""
        if not chunks:
            logger.warning("No chunks to index for BM25")
            return

        self._corpus_chunks = list(chunks)
        self._corpus_tokens = [tokenize_chinese(c.content) for c in chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens)
        logger.info("BM25 index built: %d documents", len(chunks))

    def rebuild_from_store(self) -> None:
        """Rebuild BM25 index by fetching all chunks from the vector store."""
        if self._store is None:
            logger.error("No store available — cannot build BM25 index")
            return

        # Get all chunks from store (we need all documents)
        try:
            count = self._store.count()
            if count == 0:
                logger.warning("Store is empty — BM25 index will be empty")
                return

            # ChromaDB: get all documents
            all_docs = self._store.collection.get()
            chunks = []
            if all_docs and all_docs.get("ids"):
                for i, chunk_id in enumerate(all_docs["ids"]):
                    metadata = all_docs.get("metadatas", [{}])[i] if all_docs.get("metadatas") else {}
                    document = all_docs.get("documents", [""])[i] if all_docs.get("documents") else ""
                    chunks.append(
                        Chunk(
                            id=chunk_id,
                            document_id=metadata.get("document_id", ""),
                            content=document,
                            index=int(metadata.get("chunk_index", i)),
                            metadata=metadata,
                        )
                    )
            self.build_index(chunks)
        except Exception as e:
            logger.error("Failed to rebuild BM25 index: %s", e)

    # ── retrieve ───────────────────────────────────────────────────

    def retrieve(
        self,
        query_vector: list[float] | None = None,
        top_k: int = 5,
        query_text: str = "",
    ) -> list[Chunk]:
        """Hybrid retrieval: BM25 + vector → RRF fusion.

        Args:
            query_vector: Dense embedding vector (from embedder)
            top_k: Number of results to return
            query_text: Raw query text (used for BM25)

        Returns:
            Ranked list of Chunks
        """
        if self._store is None:
            logger.error("No store available for retrieval")
            return []

        bm25_chunks: list[tuple[Chunk, float]] = []
        vector_chunks: list[tuple[Chunk, float]] = []

        # ── BM25 search ──────────────────────────────────────────
        if query_text and self._bm25 is not None:
            query_tokens = tokenize_chinese(query_text)
            if query_tokens:
                scores = self._bm25.get_scores(query_tokens)
                # Get top candidates
                top_indices = np.argsort(scores)[::-1][:self._candidate_pool]
                for idx in top_indices:
                    if scores[idx] > 0:
                        bm25_chunks.append((self._corpus_chunks[idx], float(scores[idx])))

        # ── Vector search ────────────────────────────────────────
        if query_vector is not None:
            try:
                vector_results = self._store.search(query_vector, top_k=self._candidate_pool)
                # Assign scores based on position (cosine similarity from ChromaDB)
                for i, chunk in enumerate(vector_results):
                    # Normalize position to a score (higher = better)
                    score = 1.0 - (i / max(1, len(vector_results)))
                    vector_chunks.append((chunk, score))
            except Exception as e:
                logger.error("Vector search failed: %s", e)

        # ── RRF Fusion ───────────────────────────────────────────
        if not bm25_chunks and not vector_chunks:
            return []

        if not bm25_chunks:
            return [c for c, _ in vector_chunks[:top_k]]
        if not vector_chunks:
            return [c for c, _ in bm25_chunks[:top_k]]

        # Reciprocal Rank Fusion
        rrf_scores: dict[str, float] = {}

        # BM25 ranks
        bm25_chunks.sort(key=lambda x: -x[1])
        for rank, (chunk, _) in enumerate(bm25_chunks):
            rrf_scores[chunk.id] = rrf_scores.get(chunk.id, 0) + (
                self._bm25_weight / (self._rrf_k + rank + 1)
            )

        # Vector ranks
        vector_chunks.sort(key=lambda x: -x[1])
        for rank, (chunk, _) in enumerate(vector_chunks):
            rrf_scores[chunk.id] = rrf_scores.get(chunk.id, 0) + (
                self._vector_weight / (self._rrf_k + rank + 1)
            )

        # Sort by RRF score and return top_k
        id_to_chunk: dict[str, Chunk] = {}
        for c, _ in bm25_chunks:
            id_to_chunk[c.id] = c
        for c, _ in vector_chunks:
            id_to_chunk[c.id] = c

        ranked = sorted(rrf_scores.items(), key=lambda x: -x[1])
        result = [id_to_chunk[cid] for cid, _ in ranked[:top_k] if cid in id_to_chunk]

        logger.debug(
            "Hybrid: BM25=%d + Vec=%d → RRF=%d → top_%d=%d",
            len(bm25_chunks), len(vector_chunks), len(rrf_scores), top_k, len(result),
        )
        return result

    def retrieve_with_query(self, question: str, top_k: int = 5) -> list[Chunk]:
        """Convenience: embed + hybrid retrieve in one call."""
        if self._embedder is None:
            logger.error("No embedder available")
            # Fallback to BM25 only
            return self.retrieve(query_vector=None, top_k=top_k, query_text=question)

        query_vec = self._embedder.embed_query(question)
        return self.retrieve(
            query_vector=query_vec,
            top_k=top_k,
            query_text=question,
        )

    def retrieve_with_trace(
        self, question: str, top_k: int = 5
    ) -> tuple[list[Chunk], list[Chunk]]:
        """Retrieve with source tracing — returns (bm25_chunks, vector_chunks).

        This allows the UI to show which chunks came from which retrieval method.
        """
        if self._embedder is None:
            logger.error("No embedder available")
            bm25 = self.retrieve(query_vector=None, top_k=top_k, query_text=question)
            return bm25, []

        query_vec = self._embedder.embed_query(question)

        # BM25-only results
        bm25_chunks: list[Chunk] = []
        if question and self._bm25 is not None:
            query_tokens = tokenize_chinese(question)
            if query_tokens:
                scores = self._bm25.get_scores(query_tokens)
                top_indices = __import__('numpy').argsort(scores)[::-1][:top_k]
                for idx in top_indices:
                    if scores[idx] > 0:
                        bm25_chunks.append(self._corpus_chunks[idx])

        # Vector-only results
        vector_chunks: list[Chunk] = []
        try:
            vector_chunks = self._store.search(query_vec, top_k=top_k)
        except Exception as e:
            logger.error("Vector search failed: %s", e)

        return bm25_chunks, vector_chunks

    # ── stats ─────────────────────────────────────────────────────

    @property
    def bm25_ready(self) -> bool:
        return self._bm25 is not None and len(self._corpus_chunks) > 0

    def get_stats(self) -> dict:
        return {
            "bm25_docs": len(self._corpus_chunks),
            "bm25_ready": self.bm25_ready,
            "rrf_k": self._rrf_k,
            "bm25_weight": self._bm25_weight,
            "vector_weight": self._vector_weight,
        }
