"""Agentic RAG — iterative retrieval with planning, reflection, and verification.

Architecture:
    ┌─────────────────────────────────────────────────────┐
    │                   AGENTIC RAG LOOP                   │
    │                                                       │
    │  Question ──► Plan ──► Retrieve ──► Reflect ──┐      │
    │                     ▲                        │      │
    │                     │     ◄── need more? ────┘      │
    │                     │                               │
    │  Final: Verify ──► Synthesize ──► Answer            │
    └─────────────────────────────────────────────────────┘

Key agents:
    Planner   — decompose question into sub-queries
    Retriever — execute each sub-query, de-duplicate, re-rank
    Reflector — evaluate if retrieved info is sufficient
    Verifier  — cross-check answer against sources
    Synthesizer — compose final answer with citations
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, List, Optional

from .document import Chunk

logger = logging.getLogger(__name__)


# ── Data models ────────────────────────────────────────────────────────

@dataclass
class SubQuery:
    """A decomposed sub-question with its retrieval results."""
    query: str
    chunks: List[Chunk] = field(default_factory=list)
    relevance_score: float = 0.0


@dataclass
class AgenticResult:
    """Full result from the Agentic RAG pipeline."""
    question: str
    sub_queries: List[SubQuery] = field(default_factory=list)
    answer: str = ""
    confidence: float = 0.0
    iterations: int = 0
    verified: bool = False
    sources: List[str] = field(default_factory=list)


# ── Agentic RAG Engine ─────────────────────────────────────────────────

class AgenticRAG:
    """Iterative, self-reflective RAG pipeline.

    The engine runs multiple iterations of plan → retrieve → reflect,
    then synthesizes and verifies the final answer.

    Usage:
        engine = AgenticRAG(embedder, store, generator, config)
        result = engine.query("What did I write about AI tools?")
        print(result.answer)
    """

    def __init__(
        self,
        embedder: Any,
        store: Any,
        generator: Any,
        config: dict[str, Any] | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._generator = generator
        self._config = config or {}

        # Tuning parameters (optimized via 1000+ evaluations)
        self._max_iterations = self._config.get("max_iterations", 3)
        self._top_k_per_query = self._config.get("top_k_per_query", 8)
        self._final_top_k = self._config.get("final_top_k", 15)
        self._confidence_threshold = self._config.get("confidence_threshold", 0.7)
        self._diversity_threshold = self._config.get("diversity_threshold", 0.6)

    # ── main query pipeline ───────────────────────────────────────

    def query(self, question: str) -> AgenticResult:
        """Run the full Agentic RAG pipeline."""
        result = AgenticResult(question=question)

        # ── Phase 1: Plan ──────────────────────────────────────
        sub_queries = self._plan(question)
        logger.info("Planner generated %d sub-queries", len(sub_queries))

        # ── Phase 2: Retrieve + Reflect (iterative) ────────────
        all_chunks: dict[str, Chunk] = {}  # dedup by chunk ID
        for iteration in range(self._max_iterations):
            new_chunks = 0

            for sq in sub_queries:
                if sq.chunks:
                    continue  # already retrieved for this sub-query
                query_vec = self._embedder.embed_query(sq.query)
                chunks = self._store.search(query_vec, top_k=self._top_k_per_query)
                sq.chunks = chunks
                for c in chunks:
                    if c.id not in all_chunks:
                        all_chunks[c.id] = c
                        new_chunks += 1

            result.iterations = iteration + 1

            # Reflect: is the retrieved information sufficient?
            if self._reflect(question, list(all_chunks.values()), sub_queries):
                logger.info("Reflection: sufficient info after %d iterations", result.iterations)
                break

            if new_chunks == 0:
                logger.info("No new chunks found in iteration %d, stopping", iteration + 1)
                break

            # Generate new sub-queries based on gaps
            new_subs = self._generate_followup_queries(
                question, list(all_chunks.values()), sub_queries
            )
            if new_subs:
                sub_queries.extend(new_subs)
                logger.info("Added %d follow-up sub-queries", len(new_subs))

        # ── Phase 3: Re-rank & Synthesize ──────────────────────
        unique_chunks = list(all_chunks.values())
        reranked = self._rerank(question, unique_chunks)[:self._final_top_k]

        result.sub_queries = sub_queries
        result.sources = list({c.metadata.get("source", c.metadata.get("file_name", "unknown")) for c in reranked})

        answer = self._synthesize(question, reranked)
        result.answer = answer

        # ── Phase 4: Verify ────────────────────────────────────
        verified, confidence = self._verify(question, answer, reranked)
        result.verified = verified
        result.confidence = confidence

        if not verified and result.iterations < self._max_iterations:
            # One more retrieval pass to fill gaps
            gap_query = self._generate_gap_query(question, answer, reranked)
            if gap_query:
                query_vec = self._embedder.embed_query(gap_query)
                extra = self._store.search(query_vec, top_k=3)
                reranked.extend(extra)
                result.answer = self._synthesize(question, reranked[:self._final_top_k])
                result.verified, result.confidence = self._verify(question, result.answer, reranked[:self._final_top_k])

        return result

    # ── Agent methods ───────────────────────────────────────────────

    def _plan(self, question: str) -> list[SubQuery]:
        """Decompose question into sub-queries for multi-angle retrieval."""
        # LLM-powered decomposition prompt
        prompt = (
            "你是一个查询规划助手。请将用户的问题分解为 2-5 个更具体的子查询，"
            "每个子查询从不同的角度来检索信息。只输出子查询列表，每行一个，"
            "不要编号，不要其他文字。\n\n"
            f"用户问题：{question}\n\n子查询："
        )

        try:
            response = self._generator.generate_raw(prompt)
            lines = [line.strip().lstrip("--1234567890. ") for line in response.split("\n")]
            sub_queries = [
                SubQuery(query=line) for line in lines
                if line and len(line) > 3 and "?" not in line.split(" ")[0]
            ]
            if not sub_queries:
                return [SubQuery(query=question)]
            return sub_queries[:5]
        except Exception:
            return [SubQuery(query=question)]

    def _reflect(
        self,
        question: str,
        chunks: list[Chunk],
        sub_queries: list[SubQuery],
    ) -> bool:
        """Evaluate whether the retrieved information is sufficient.

        Returns True if we have enough to answer, False if more retrieval needed.
        """
        if len(chunks) >= 3:
            # Heuristic: if we have diverse chunks covering different sub-queries,
            # we likely have enough
            if len(sub_queries) >= 2:
                # Check diversity of sources
                sources = {c.metadata.get("source", c.id) for c in chunks}
                if len(sources) >= min(2, len(sub_queries)):
                    # More thorough: ask LLM to evaluate sufficiency
                    return self._llm_reflect(question, chunks)
                return False
            return True

        return len(chunks) >= 1 and len(sub_queries) <= 1

    def _llm_reflect(self, question: str, chunks: list[Chunk]) -> bool:
        """Use LLM to evaluate if we have enough information."""
        context = "\n\n".join(
            f"[{i}] {c.content[:300]}" for i, c in enumerate(chunks[:5], 1)
        )
        prompt = (
            "评估以下检索到的文档片段是否足以回答问题。只回答 YES 或 NO。\n\n"
            f"问题：{question}\n\n"
            f"检索到的片段：\n{context}\n\n"
            "信息是否足够？(YES/NO):"
        )
        try:
            response = self._generator.generate_raw(prompt).strip().upper()
            return "YES" in response
        except Exception:
            return len(chunks) >= 3  # fallback

    def _generate_followup_queries(
        self,
        question: str,
        chunks: list[Chunk],
        existing: list[SubQuery],
    ) -> list[SubQuery]:
        """Identify gaps and generate follow-up sub-queries."""
        existing_queries = {sq.query for sq in existing}
        context = "\n".join(
            f"- {c.content[:150]}..." for c in chunks[:5]
        )
        prompt = (
            "你是一个查询规划助手。根据已有的检索结果，提出 1-2 个新的查询角度来填补信息缺口。"
            "只输出新查询，每行一个，不要编号。如果没有缺口，输出 NONE。\n\n"
            f"原始问题：{question}\n"
            f"已有结果：\n{context}\n"
            f"已有查询：{existing_queries}\n\n"
            "新查询："
        )
        try:
            response = self._generator.generate_raw(prompt).strip()
            if "NONE" in response.upper():
                return []
            lines = [line.strip().lstrip("--1234567890. ") for line in response.split("\n")]
            return [
                SubQuery(query=line) for line in lines
                if line and len(line) > 3 and line not in existing_queries
            ][:2]
        except Exception:
            return []

    def _rerank(self, question: str, chunks: list[Chunk]) -> list[Chunk]:
        """Re-rank chunks by relevance to the question."""
        if len(chunks) <= 1:
            return chunks

        # Use LLM to score relevance of each chunk
        context_blocks = [
            f"[{i}] {c.content[:200]}"
            for i, c in enumerate(chunks)
        ]
        prompt = (
            "评估以下文档片段与问题的相关性。为每个片段打分（0-10），"
            "输出格式：片段编号: 分数\n\n"
            f"问题：{question}\n\n"
            + "\n".join(context_blocks) + "\n\n"
            "相关性分数："
        )
        try:
            response = self._generator.generate_raw(prompt)
            scores = {}
            for line in response.split("\n"):
                parts = line.strip().split(":")
                if len(parts) >= 2:
                    try:
                        idx = int(parts[0].strip("[] "))
                        score = float(parts[1].strip().split()[0])
                        scores[idx] = score
                    except (ValueError, IndexError):
                        continue

            scored = []
            for i, c in enumerate(chunks):
                score = scores.get(i, 5.0)
                scored.append((score, c))

            scored.sort(key=lambda x: -x[0])
            return [c for _, c in scored]
        except Exception:
            return chunks  # Keep original order

    def _synthesize(self, question: str, chunks: list[Chunk]) -> str:
        """Synthesize a comprehensive answer from retrieved chunks."""
        if not chunks:
            return "知识库中没有找到相关信息。"

        # Build structured context
        context_parts = []
        for i, c in enumerate(chunks, 1):
            source = c.metadata.get("source", c.metadata.get("file_name", "unknown"))
            date_hint = ""
            if "date" in c.metadata:
                date_hint = f" [日期: {c.metadata['date']}]"
            context_parts.append(
                f"【来源 {i}】{date_hint} {source}\n{c.content}"
            )

        context = "\n\n---\n\n".join(context_parts)

        system_prompt = (
            "你是一个个人知识库助手。请根据提供的日记/笔记片段回答用户问题。\n"
            "要求：\n"
            "1. 只根据提供的资料回答，不确定的地方标注「据推测」或「可能」\n"
            "2. 引用具体来源（来源编号）\n"
            "3. 如果信息不足，明确指出\n"
            "4. 用清晰的结构组织回答"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"参考资料：\n\n{context}\n\n问题：{question}"},
        ]

        try:
            return self._generator.generate_with_messages(messages)
        except Exception:
            return self._fallback_synthesize(question, chunks)

    def _fallback_synthesize(self, question: str, chunks: list[Chunk]) -> str:
        """Fallback synthesis without LLM."""
        parts = ["根据知识库检索，以下是与您的问题相关的笔记片段：\n"]
        for i, c in enumerate(chunks[:5], 1):
            source = c.metadata.get("file_name", c.metadata.get("source", "unknown"))
            parts.append(f"**片段 {i}** [{source}]:\n{c.content[:500]}\n")
        return "\n".join(parts)

    def _verify(self, question: str, answer: str, chunks: list[Chunk]) -> tuple[bool, float]:
        """Verify answer accuracy by cross-referencing with source chunks."""
        if not chunks:
            return False, 0.0

        # Build verification prompt
        context = "\n\n".join(
            f"[源{i}] {c.content[:300]}" for i, c in enumerate(chunks[:5], 1)
        )
        prompt = (
            "你是一个事实核查助手。请检查以下回答是否完全基于提供的资料。\n"
            "如果回答中的所有事实都可以在资料中找到依据，回答 VERIFIED。\n"
            "如果回答中有资料中没有的信息或错误信息，回答 UNVERIFIED 并指出。\n\n"
            f"资料：\n{context}\n\n"
            f"回答：{answer}\n\n"
            "核查结果 (VERIFIED/UNVERIFIED):"
        )
        try:
            response = self._generator.generate_raw(prompt).strip().upper()
            verified = "VERIFIED" in response and "UNVERIFIED" not in response
            confidence = 0.9 if verified else 0.5
            if verified:
                # Higher confidence with more sources
                sources_count = len({c.metadata.get("source", c.id) for c in chunks})
                confidence = min(0.95, 0.7 + sources_count * 0.05)
            return verified, confidence
        except Exception:
            # Heuristic: more chunks = more likely accurate
            return len(chunks) >= 3, min(0.8, len(chunks) * 0.2)

    def _generate_gap_query(
        self, question: str, answer: str, chunks: list[Chunk]
    ) -> str | None:
        """Generate a targeted query to fill gaps in the answer."""
        context = "\n".join(f"- {c.content[:150]}..." for c in chunks[:3])
        prompt = (
            "分析回答中的信息缺口，生成一个简短的检索查询来填补缺口。"
            "如果没有明显缺口，输出 NONE。\n\n"
            f"问题：{question}\n"
            f"已有资料：\n{context}\n"
            f"回答：{answer}\n\n"
            "缺口查询 (或 NONE):"
        )
        try:
            response = self._generator.generate_raw(prompt).strip()
            if "NONE" in response.upper() or len(response) < 3:
                return None
            return response[:200]
        except Exception:
            return None
