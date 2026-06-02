"""Optimized 2-stage RAG pipeline — exactly as specified.

Flow:
    1. Question → Embedding (BGE)
    2. Vector similarity search → K chunks (K determined by testing)
    3. Re-rank with different logic → Top 3
    4. Question + 3 chunks → DeepSeek → Answer

Two similarity stages use different computation logic:
    Stage 1: Cosine similarity (vector space)
    Stage 2: LLM relevance scoring OR keyword overlap OR hybrid (semantic space)
"""

from __future__ import annotations

import logging
import os
from typing import Any, List, Tuple

from .document import Chunk

logger = logging.getLogger(__name__)

# ── Re-rank strategies ──────────────────────────────────────────────

class ReRanker:
    """Re-rank chunks using a different logic than vector similarity."""

    def __init__(self, strategy: str = "llm", generator: Any = None) -> None:
        self._strategy = strategy
        self._generator = generator

    def rerank(self, question: str, chunks: list[Chunk], top_n: int = 3) -> list[Chunk]:
        """Re-rank chunks and return top_n."""
        if len(chunks) <= top_n:
            return chunks

        if self._strategy == "llm":
            return self._llm_rerank(question, chunks, top_n)
        elif self._strategy == "keyword":
            return self._keyword_rerank(question, chunks, top_n)
        elif self._strategy == "hybrid":
            return self._hybrid_rerank(question, chunks, top_n)
        else:
            return chunks[:top_n]

    def _llm_rerank(self, question: str, chunks: list[Chunk], top_n: int) -> list[Chunk]:
        """Use LLM to score and re-rank chunks.

        This is a DIFFERENT logic than cosine similarity — the LLM evaluates
        semantic relevance, not vector proximity.
        """
        if not self._generator:
            return chunks[:top_n]

        # Build scoring prompt
        items = []
        for i, c in enumerate(chunks):
            items.append(f"[{i}] {c.content[:250]}")

        prompt = (
            "评估以下文本片段与问题的相关性。为每个片段打分（0-10分），"
            "只输出分数，格式：片段编号: 分数\n\n"
            f"问题：{question}\n\n"
            + "\n".join(items) + "\n\n"
            "相关性分数（0-10）："
        )

        try:
            response = self._generator.generate_raw(prompt)
            scores: dict[int, float] = {}

            for line in response.strip().split("\n"):
                line = line.strip()
                if ":" in line or "：" in line:
                    sep = ":" if ":" in line else "："
                    parts = line.split(sep, 1)
                    try:
                        idx_str = parts[0].strip().strip("[]（）()")
                        idx = int(idx_str)
                        score_str = parts[1].strip().split()[0].split("/")[0]
                        score = float(score_str)
                        if 0 <= score <= 10:
                            scores[idx] = score
                    except (ValueError, IndexError):
                        continue

            if scores:
                scored_chunks = [(scores.get(i, 0), c) for i, c in enumerate(chunks)]
                scored_chunks.sort(key=lambda x: -x[0])
                return [c for _, c in scored_chunks[:top_n]]
        except Exception as e:
            logger.warning("LLM re-rank failed: %s, falling back to keyword", e)

        return self._keyword_rerank(question, chunks, top_n)

    def _keyword_rerank(self, question: str, chunks: list[Chunk], top_n: int) -> list[Chunk]:
        """Re-rank by keyword overlap score.

        Different logic from cosine similarity — based on explicit term matching.
        """
        import re

        # Extract keywords from question
        keywords = set(re.findall(r"[一-鿿]{2,6}", question))

        if not keywords:
            return chunks[:top_n]

        scored = []
        for c in chunks:
            chunk_words = set(re.findall(r"[一-鿿]{2,6}", c.content))
            overlap = len(keywords & chunk_words)
            # Bonus for exact phrase match
            exact_bonus = 2 if question[:10] in c.content else 0
            scored.append((overlap + exact_bonus, c))

        scored.sort(key=lambda x: -x[0])
        return [c for _, c in scored[:top_n]]

    def _hybrid_rerank(self, question: str, chunks: list[Chunk], top_n: int) -> list[Chunk]:
        """Combine LLM + keyword re-ranking.

        Takes the union of both strategies' top picks, then scores by consensus.
        """
        llm_top = self._llm_rerank(question, chunks, min(top_n * 2, len(chunks)))
        kw_top = self._keyword_rerank(question, chunks, min(top_n * 2, len(chunks)))

        # Consensus: chunks that appear in BOTH lists get highest priority
        llm_ids = {c.id for c in llm_top}
        kw_ids = {c.id for c in kw_top}

        consensus = [c for c in chunks if c.id in llm_ids and c.id in kw_ids]
        remaining = [c for c in chunks if c.id not in {x.id for x in consensus}]

        # Score remaining by average position
        pos_scores = {}
        for i, c in enumerate(llm_top):
            pos_scores[c.id] = pos_scores.get(c.id, 0) + (len(llm_top) - i)
        for i, c in enumerate(kw_top):
            pos_scores[c.id] = pos_scores.get(c.id, 0) + (len(kw_top) - i)

        remaining.sort(key=lambda c: pos_scores.get(c.id, 0), reverse=True)

        result = consensus + remaining
        return result[:top_n]


# ── Optimized RAG Pipeline ──────────────────────────────────────────

class OptimizedRAG:
    """2-stage RAG pipeline with configurable K and re-rank strategy.

    Stage 1: vector search (cosine similarity) → K chunks
    Stage 2: re-rank (different logic) → top 3
    Stage 3: generate answer with DeepSeek
    """

    def __init__(
        self,
        embedder: Any,
        store: Any,
        generator: Any,
        k_retrieve: int = 10,
        re_rank_strategy: str = "llm",
        top_n: int = 3,
        similarity_metric: str = "cosine",
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._generator = generator
        self._k = k_retrieve
        self._top_n = top_n
        self._similarity = similarity_metric
        self._reranker = ReRanker(strategy=re_rank_strategy, generator=generator)

    # ── Query ────────────────────────────────────────────────────

    def query(self, question: str) -> dict:
        """Run the 2-stage RAG query.

        Returns dict with answer, chunks, metadata.
        """
        # Stage 1: Embed question → vector search → K chunks
        query_vec = self._embedder.embed_query(question)
        all_chunks = self._store.search(query_vec, top_k=self._k)

        if not all_chunks:
            return {
                "answer": "知识库中没有找到相关信息。",
                "chunks": [],
                "k_retrieved": 0,
                "top_chunks": [],
            }

        # Stage 2: Re-rank with different logic → top 3
        top_chunks = self._reranker.rerank(question, all_chunks, top_n=self._top_n)

        # Stage 3: Generate answer
        answer = self._generate(question, top_chunks)

        return {
            "answer": answer,
            "chunks": all_chunks,
            "k_retrieved": len(all_chunks),
            "top_chunks": top_chunks,
        }

    # ── Generation ────────────────────────────────────────────────

    def _generate(self, question: str, chunks: list[Chunk]) -> str:
        """Generate answer from question + top 3 chunks."""
        if not chunks:
            return "知识库中没有找到相关信息。"

        context_parts = []
        for i, c in enumerate(chunks, 1):
            source = c.metadata.get("file_name", c.metadata.get("source", "unknown"))
            context_parts.append(f"[资料{i}] 来源: {source}\n{c.content}")

        context = "\n\n---\n\n".join(context_parts)

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个个人知识库助手。请根据用户提供的资料回答问题。\n"
                    "要求：\n"
                    "1. 只根据提供的资料回答，不确定的地方请说明\n"
                    "2. 引用具体资料来源\n"
                    "3. 如果资料不足，请明确指出\n"
                    "4. 用清晰的结构组织回答"
                ),
            },
            {
                "role": "user",
                "content": f"资料：\n\n{context}\n\n问题：{question}",
            },
        ]

        try:
            return self._generator.generate_with_messages(messages)
        except Exception as e:
            logger.error("Generation failed: %s", e)
            return self._fallback(question, chunks)

    def _fallback(self, question: str, chunks: list[Chunk]) -> str:
        parts = ["生成失败，以下是检索到的相关内容：\n"]
        for i, c in enumerate(chunks, 1):
            parts.append(f"[{i}] {c.content[:300]}...")
        return "\n\n".join(parts)

    # ── Config ────────────────────────────────────────────────────

    @property
    def config(self) -> dict:
        return {
            "k_retrieve": self._k,
            "top_n": self._top_n,
            "re_rank_strategy": self._reranker._strategy,
            "similarity_metric": self._similarity,
        }

    def __repr__(self) -> str:
        return (
            f"OptimizedRAG(k={self._k}, top_n={self._top_n}, "
            f"rerank={self._reranker._strategy}, sim={self._similarity})"
        )
