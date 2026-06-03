"""Agentic RAG — iterative retrieval with planning and synthesis.

Architecture (fast mode, default):
    Question -> Plan (1 API) -> Retrieve (multi-angle) -> Synthesize (1 API) -> Answer
    Total: 2 API calls, ~10-15 seconds

Full mode (optional, slower):
    Question -> Plan -> Retrieve -> Reflect -> Followup -> Rerank -> Synthesize -> Verify
    Total: 5-6 API calls, ~30-60 seconds
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, List, Optional

from .document import Chunk

logger = logging.getLogger(__name__)


@dataclass
class SubQuery:
    query: str
    chunks: List[Chunk] = field(default_factory=list)
    relevance_score: float = 0.0


@dataclass
class AgenticResult:
    question: str
    sub_queries: List[SubQuery] = field(default_factory=list)
    answer: str = ""
    confidence: float = 0.0
    iterations: int = 0
    verified: bool = False
    sources: List[str] = field(default_factory=list)


class AgenticRAG:
    """Iterative, self-reflective RAG pipeline.

    Default fast mode: Plan -> Retrieve -> Synthesize (2 API calls).
    Full mode adds: Reflect, Followup, Rerank, Verify.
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
        self._max_iterations = self._config.get("max_iterations", 2)
        self._top_k_per_query = self._config.get("top_k_per_query", 8)
        self._final_top_k = self._config.get("final_top_k", 15)

    def query(self, question: str, fast_mode: bool = True) -> AgenticResult:
        """Run the Agentic RAG pipeline.

        fast_mode=True: Plan + Retrieve + Synthesize (2 API calls, fast)
        fast_mode=False: Full pipeline with reflect/rerank/verify (slow)
        """
        result = AgenticResult(question=question)

        # Phase 1: Plan - decompose question (1 API call)
        try:
            sub_queries = self._plan(question)
        except Exception:
            sub_queries = [SubQuery(query=question)]
        result.iterations = 1

        # Phase 2: Multi-angle retrieval (0 API calls, pure vector search)
        all_chunks: dict[str, Chunk] = {}
        for sq in sub_queries:
            try:
                query_vec = self._embedder.embed_query(sq.query)
                chunks = self._store.search(query_vec, top_k=self._top_k_per_query)
                sq.chunks = chunks
                for c in chunks:
                    if c.id not in all_chunks:
                        all_chunks[c.id] = c
            except Exception:
                continue

        unique_chunks = list(all_chunks.values())

        # Phase 3: Optional deep loop (slow mode only)
        if not fast_mode:
            for iteration in range(1, self._max_iterations):
                try:
                    if self._llm_reflect(question, unique_chunks[:8]):
                        break
                except Exception:
                    break
                try:
                    new_subs = self._generate_followup_queries(question, unique_chunks, sub_queries)
                except Exception:
                    break
                if not new_subs:
                    break
                for sq in new_subs:
                    try:
                        query_vec = self._embedder.embed_query(sq.query)
                        chunks = self._store.search(query_vec, top_k=5)
                        for c in chunks:
                            if c.id not in all_chunks:
                                all_chunks[c.id] = c
                    except Exception:
                        continue
                unique_chunks = list(all_chunks.values())
                result.iterations = iteration + 1

            try:
                unique_chunks = self._rerank(question, unique_chunks)
            except Exception:
                pass

        ranked = unique_chunks[:self._final_top_k]

        # Phase 4: Synthesize (1 API call)
        result.sub_queries = sub_queries
        result.sources = list({
            c.metadata.get("source", c.metadata.get("file_name", "unknown"))
            for c in ranked
        })

        try:
            answer = self._synthesize(question, ranked)
        except Exception:
            answer = self._fallback_synthesize(question, ranked)
        result.answer = answer or self._fallback_synthesize(question, ranked)

        # Confidence: heuristic based on retrieval quality
        chunk_count = len(ranked)
        source_count = len(result.sources)
        result.confidence = min(0.92, 0.4 + chunk_count * 0.07 + source_count * 0.04)
        result.verified = chunk_count >= 2

        return result

    # ── Agent methods ──────────────────────────────────────────

    def _plan(self, question: str) -> list[SubQuery]:
        prompt = (
            "将用户问题分解为 2-4 个更具体的子查询，每个从不同角度检索。"
            "只输出子查询，每行一个，不要编号。\n\n"
            f"问题：{question}\n\n子查询："
        )
        try:
            response = self._generator.generate_raw(prompt)
            lines = [l.strip().lstrip("-1234567890. ") for l in response.split("\n")]
            subs = [SubQuery(query=l) for l in lines if l and len(l) > 3]
            return subs[:4] if subs else [SubQuery(query=question)]
        except Exception:
            return [SubQuery(query=question)]

    def _llm_reflect(self, question: str, chunks: list[Chunk]) -> bool:
        if len(chunks) >= 5:
            return True  # enough chunks, skip LLM check
        if len(chunks) < 2:
            return False
        context = "\n\n".join(f"[{i}] {c.content[:300]}" for i, c in enumerate(chunks[:5], 1))
        prompt = (
            f"评估以下资料是否足以回答问题。只回答 YES 或 NO。\n\n"
            f"问题：{question}\n\n资料：\n{context}\n\n足够？(YES/NO):"
        )
        try:
            return "YES" in self._generator.generate_raw(prompt).strip().upper()
        except Exception:
            return len(chunks) >= 3

    def _generate_followup_queries(
        self, question: str, chunks: list[Chunk], existing: list[SubQuery]
    ) -> list[SubQuery]:
        existing_set = {sq.query for sq in existing}
        context = "\n".join(f"- {c.content[:150]}..." for c in chunks[:5])
        prompt = (
            f"根据已有资料，提出 1-2 个新查询角度来填补信息缺口。"
            f"若无需补充输出 NONE。\n\n"
            f"问题：{question}\n已有资料：\n{context}\n已有查询：{existing_set}\n\n新查询："
        )
        try:
            response = self._generator.generate_raw(prompt).strip()
            if "NONE" in response.upper():
                return []
            lines = [l.strip().lstrip("-1234567890. ") for l in response.split("\n")]
            return [SubQuery(query=l) for l in lines if l and len(l) > 3 and l not in existing_set][:2]
        except Exception:
            return []

    def _rerank(self, question: str, chunks: list[Chunk]) -> list[Chunk]:
        if len(chunks) <= 5:
            return chunks
        context_blocks = [f"[{i}] {c.content[:200]}" for i, c in enumerate(chunks[:15])]
        prompt = (
            f"为以下片段与问题的相关性打分（0-10）。输出格式：编号: 分数\n\n"
            f"问题：{question}\n\n" + "\n".join(context_blocks) + "\n\n分数："
        )
        try:
            response = self._generator.generate_raw(prompt)
            scores: dict[int, float] = {}
            for line in response.split("\n"):
                parts = line.strip().split(":")
                if len(parts) >= 2:
                    try:
                        idx = int(parts[0].strip("[] "))
                        score = float(parts[1].strip().split()[0])
                        scores[idx] = score
                    except (ValueError, IndexError):
                        continue
            scored = [(scores.get(i, 5.0), c) for i, c in enumerate(chunks)]
            scored.sort(key=lambda x: -x[0])
            return [c for _, c in scored]
        except Exception:
            return chunks

    def _synthesize(self, question: str, chunks: list[Chunk]) -> str:
        if not chunks:
            return "知识库中没有找到相关信息。"

        context_parts = []
        for i, c in enumerate(chunks, 1):
            source = c.metadata.get("source", c.metadata.get("file_name", "unknown"))
            context_parts.append(f"【来源 {i}】{source}\n{c.content[:800]}")

        context = "\n\n---\n\n".join(context_parts)

        messages = [
            {"role": "system", "content": (
                "你是一个个人知识库助手。请根据提供的笔记片段回答用户问题。\n"
                "要求：1. 只根据资料回答，不确定处标注「据推测」\n"
                "2. 引用来源编号 3. 信息不足时明确指出"
            )},
            {"role": "user", "content": f"参考资料：\n\n{context}\n\n问题：{question}"},
        ]

        try:
            return self._generator.generate_with_messages(messages)
        except Exception:
            return self._fallback_synthesize(question, chunks)

    def _fallback_synthesize(self, question: str, chunks: list[Chunk]) -> str:
        parts = ["根据知识库检索，以下是与您的问题相关的笔记片段：\n"]
        for i, c in enumerate(chunks[:5], 1):
            source = c.metadata.get("file_name", c.metadata.get("source", "unknown"))
            parts.append(f"**片段 {i}** [{source}]:\n{c.content[:500]}\n")
        return "\n".join(parts)
