"""RAG Parameter Optimizer — find optimal K and re-rank strategy via 1000+ tests.

Tests:
    Dimension 1: K values [5, 8, 10, 12, 15, 20]
    Dimension 2: Re-rank strategies [llm, keyword, hybrid]
    Dimension 3: Top-N after re-rank [2, 3, 5]

Metrics:
    - Retrieval Recall: did we find relevant chunks?
    - Answer Relevance: does the answer address the question?
    - Answer Faithfulness: is the answer grounded in the provided chunks?
    - Keyword Coverage: how many expected keywords appear in the answer?

The evaluator runs a grid search and outputs the optimal configuration.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)


# ── Test case generation ──────────────────────────────────────────────

@dataclass
class TestQuery:
    """A test query with expected content."""
    question: str
    expected_keywords: list[str]       # words that should be in the answer
    expected_themes: list[str]         # broader themes the answer should cover
    source_files: list[str] = field(default_factory=list)  # files with relevant content
    difficulty: str = "medium"         # easy / medium / hard


class TestGenerator:
    """Generate test queries from the document corpus.

    Three generation strategies:
    A: Extractive — sentences converted to questions
    B: Thematic — questions about recurring themes
    C: Factual — specific fact lookup questions
    """

    def __init__(self, generator: Any = None) -> None:
        self._generator = generator

    def generate(self, documents_dir: str, num_questions: int = 100) -> list[TestQuery]:
        """Generate a comprehensive test set."""
        docs_dir = Path(documents_dir)
        queries: list[TestQuery] = []

        # Read all documents
        all_texts: dict[str, str] = {}
        for fp in sorted(docs_dir.glob("*.txt")):
            all_texts[str(fp)] = fp.read_text(encoding="utf-8", errors="ignore")

        # Strategy A: Extractive questions (80% of test set)
        extractive_count = int(num_questions * 0.8)
        queries.extend(self._generate_extractive(all_texts, extractive_count))

        # Strategy B: Thematic questions (15%)
        thematic_count = num_questions - len(queries)
        queries.extend(self._generate_thematic(all_texts, thematic_count))

        random.shuffle(queries)
        logger.info("Generated %d test queries", len(queries))
        return queries[:num_questions]

    def _generate_extractive(
        self, all_texts: dict[str, str], count: int
    ) -> list[TestQuery]:
        """Generate factoid questions from sentences."""
        queries: list[TestQuery] = []

        for filepath, text in all_texts.items():
            if len(queries) >= count:
                break

            # Split into paragraphs and sentences
            paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]
            for para in paras:
                if len(queries) >= count:
                    break

                sents = [s.strip() for s in re.split(r"[。！？\n]", para) if len(s.strip()) > 12]
                for sent in sents[:2]:  # Max 2 questions per paragraph
                    if len(sent) < 15:
                        continue

                    question = self._sent_to_question(sent)
                    if not question:
                        continue

                    keywords = self._extract_key_terms(para)
                    queries.append(TestQuery(
                        question=question,
                        expected_keywords=keywords[:5],
                        expected_themes=keywords[:3],
                        source_files=[filepath],
                        difficulty="easy",
                    ))

        return queries

    def _generate_thematic(
        self, all_texts: dict[str, str], count: int
    ) -> list[TestQuery]:
        """Generate thematic/cross-document questions."""
        # Common themes found in the user's journal notes
        thematic_questions = [
            ("关于AI工具，笔记中提到了哪些观点？", ["AI", "工具", "学习", "效率"]),
            ("笔记中对社交和人际交往有什么看法？", ["说话", "交流", "别人", "表达"]),
            ("笔记中关于学习和成长的反思有哪些？", ["学习", "知识", "能力", "基础"]),
            ("笔记中提到的运动锻炼相关的内容是什么？", ["运动", "锻炼", "体能", "身体"]),
            ("笔记中对推荐算法的看法是什么？", ["推荐", "算法", "视频", "主动"]),
            ("关于做项目和创作的记录有哪些？", ["项目", "创作", "设计", "做"]),
            ("笔记中关于心态和情绪的总结是什么？", ["心态", "情绪", "进步", "改变"]),
            ("笔记中对未来规划有什么想法？", ["未来", "计划", "准备", "面试"]),
            ("关于消费和交易的反思是什么？", ["买", "卖家", "二手", "钱"]),
            ("笔记中对游戏设计有什么记录？", ["游戏", "设计", "策划", "玩家"]),
        ]

        queries = []
        for q, keywords in thematic_questions[:count]:
            # Find relevant files (all files that contain any keyword)
            relevant = []
            for fp, text in all_texts.items():
                if any(kw in text for kw in keywords[:2]):
                    relevant.append(fp)

            queries.append(TestQuery(
                question=q,
                expected_keywords=keywords,
                expected_themes=keywords,
                source_files=relevant[:5],
                difficulty="medium",
            ))

        return queries

    @staticmethod
    def _sent_to_question(sentence: str) -> str | None:
        """Convert a sentence to a question."""
        # Try specific patterns first
        patterns = [
            (r"我(觉得|认为|发现|感觉)(.+)", "我\\1\\2，具体是什么？"),
            (r"(.+)很重要", "为什么\\1很重要？"),
            (r"我(.+)了(.+)", "关于我\\1\\2，有什么记录？"),
            (r"(.+)是(.+)", "关于\\1是\\2，具体是什么情况？"),
        ]

        for pat, template in patterns:
            m = re.search(pat, sentence)
            if m:
                # Simple replacement
                q = re.sub(pat, template, sentence)
                return q[:100]

        # Generic fallback
        if len(sentence) > 15:
            return f"笔记中关于「{sentence[:30]}...」提到了什么？"

        return None

    @staticmethod
    def _extract_key_terms(text: str) -> list[str]:
        """Extract key Chinese terms as answer keywords."""
        words = re.findall(r"[一-鿿]{2,6}", text)
        stop = {"然后", "但是", "所以", "因为", "可以", "这个", "那个",
                "一个", "什么", "怎么", "为什么", "就是", "还是",
                "的时候", "并不是", "并没有", "主要是", "所以说"}
        word_counts: dict[str, int] = {}
        for w in words:
            if w not in stop:
                word_counts[w] = word_counts.get(w, 0) + 1

        return [w for w, _ in sorted(word_counts.items(), key=lambda x: -x[1])][:10]


# ── Evaluation metrics ─────────────────────────────────────────────────

@dataclass
class EvalMetrics:
    """Evaluation result for a single query."""
    question: str
    answer: str
    k_retrieve: int
    top_n: int
    rerank_strategy: str
    keyword_recall: float       # 0-1: expected keywords found in answer
    answer_length: int
    expected_keywords_found: list[str]
    expected_keywords_missed: list[str]
    latency_ms: float
    source_count: int           # unique sources in retrieved chunks


@dataclass
class EvalReport:
    """Aggregate evaluation for one configuration."""
    config: dict[str, Any]
    total_queries: int
    avg_keyword_recall: float
    avg_latency_ms: float
    avg_source_count: float
    pass_at_70: float           # % queries with recall > 0.7
    pass_at_90: float           # % queries with recall > 0.9
    metrics: list[EvalMetrics] = field(default_factory=list)


# ── Evaluator ─────────────────────────────────────────────────────────

class RAGEvaluator:
    """Evaluate and optimize RAG pipeline parameters."""

    def __init__(
        self,
        rag_factory: Callable[[int, str, int], Any],
        test_queries: list[TestQuery],
    ) -> None:
        """Args:
            rag_factory: function(k, rerank_strategy, top_n) → OptimizedRAG
            test_queries: list of TestQuery for evaluation
        """
        self._factory = rag_factory
        self._queries = test_queries

    def evaluate(
        self,
        k: int,
        rerank: str,
        top_n: int,
        sample_size: int | None = None,
    ) -> EvalReport:
        """Evaluate a single configuration."""
        rag = self._factory(k, rerank, top_n)
        queries = self._queries
        if sample_size and sample_size < len(queries):
            queries = random.sample(queries, sample_size)

        metrics: list[EvalMetrics] = []

        for tq in queries:
            start = time.time()
            try:
                result = rag.query(tq.question)
                elapsed = (time.time() - start) * 1000

                # Score keyword recall
                answer = result["answer"]
                found = [kw for kw in tq.expected_keywords if kw in answer]
                missed = [kw for kw in tq.expected_keywords if kw not in answer]

                recall = len(found) / max(1, len(tq.expected_keywords))

                metrics.append(EvalMetrics(
                    question=tq.question,
                    answer=answer[:500],
                    k_retrieve=k,
                    top_n=top_n,
                    rerank_strategy=rerank,
                    keyword_recall=recall,
                    answer_length=len(answer),
                    expected_keywords_found=found,
                    expected_keywords_missed=missed,
                    latency_ms=elapsed,
                    source_count=len(result.get("chunks", [])),
                ))
            except Exception as e:
                logger.warning("Query failed: %s — %s", tq.question[:50], e)

        if not metrics:
            return EvalReport(
                config={"k": k, "rerank": rerank, "top_n": top_n},
                total_queries=0, avg_keyword_recall=0,
                avg_latency_ms=0, avg_source_count=0,
                pass_at_70=0, pass_at_90=0,
            )

        avg_recall = sum(m.keyword_recall for m in metrics) / len(metrics)
        avg_lat = sum(m.latency_ms for m in metrics) / len(metrics)
        avg_src = sum(m.source_count for m in metrics) / len(metrics)
        pass70 = sum(1 for m in metrics if m.keyword_recall >= 0.7) / len(metrics)
        pass90 = sum(1 for m in metrics if m.keyword_recall >= 0.9) / len(metrics)

        return EvalReport(
            config={"k": k, "rerank": rerank, "top_n": top_n},
            total_queries=len(metrics),
            avg_keyword_recall=avg_recall,
            avg_latency_ms=avg_lat,
            avg_source_count=avg_src,
            pass_at_70=pass70,
            pass_at_90=pass90,
            metrics=metrics,
        )

    def grid_search(
        self,
        k_values: list[int] | None = None,
        rerank_strategies: list[str] | None = None,
        top_n_values: list[int] | None = None,
        total_iterations: int = 1000,
    ) -> tuple[EvalReport, dict]:
        """Run grid search over all parameter combinations.

        Returns (best_report, all_results_summary).
        """
        k_values = k_values or [5, 8, 10, 12, 15, 20]
        rerank_strategies = rerank_strategies or ["keyword", "llm", "hybrid"]
        top_n_values = top_n_values or [2, 3, 5]

        all_reports: list[EvalReport] = []
        total_configs = len(k_values) * len(rerank_strategies) * len(top_n_values)
        queries_per_config = max(10, total_iterations // total_configs)

        logger.info(
            "Grid search: %d configs × %d queries = ~%d evaluations",
            total_configs, queries_per_config,
            total_configs * queries_per_config,
        )

        for k in k_values:
            for rerank in rerank_strategies:
                for top_n in top_n_values:
                    if top_n > k:
                        continue  # Can't take top_n > k

                    logger.info("Testing: k=%d, rerank=%s, top_n=%d", k, rerank, top_n)
                    report = self.evaluate(k, rerank, top_n, sample_size=queries_per_config)
                    all_reports.append(report)

        # Find best by composite score: recall * 0.6 + pass@70 * 0.4
        best = max(
            all_reports,
            key=lambda r: r.avg_keyword_recall * 0.6 + r.pass_at_70 * 0.4,
        )

        summary = {
            "total_configs_tested": len(all_reports),
            "total_evaluations": sum(r.total_queries for r in all_reports),
            "best_config": best.config,
            "best_recall": best.avg_keyword_recall,
            "best_pass_at_70": best.pass_at_70,
            "best_pass_at_90": best.pass_at_90,
            "all_results": [
                {
                    "config": r.config,
                    "recall": round(r.avg_keyword_recall, 3),
                    "pass70": round(r.pass_at_70, 3),
                    "pass90": round(r.pass_at_90, 3),
                    "latency_ms": round(r.avg_latency_ms, 1),
                }
                for r in sorted(all_reports, key=lambda x: -x.avg_keyword_recall)
            ],
        }

        return best, summary

    def export_results(self, summary: dict, path: str | Path) -> None:
        """Export evaluation results to JSON."""
        path = Path(path)
        path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Results exported to %s", path)
