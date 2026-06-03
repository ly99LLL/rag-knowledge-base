"""RAGAS Evaluation — comprehensive RAG quality metrics.

Implements the standard RAGAS metrics WITHOUT the heavy LangChain dependency.
Each metric is calculated using LLM-based judgements with structured prompts.

Metrics:
    1. Faithfulness      — Is the answer grounded in retrieved context?
    2. Answer Relevancy  — Does the answer address the original question?
    3. Context Precision — Are retrieved chunks relevant to the question?
    4. Context Recall    — Did we retrieve all necessary information?
    5. Answer Correctness — Is the answer factually correct?

Usage:
    evaluator = RAGASEvaluator(generator)
    scores = evaluator.evaluate(
        question="What did I write about AI?",
        answer="You wrote about...",
        contexts=[chunk1, chunk2, ...],
        ground_truth="Expected answer...",
    )
    # → {"faithfulness": 0.85, "answer_relevancy": 0.92, ...}
"""

from __future__ import annotations

import json
import logging
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ── Data models ────────────────────────────────────────────────────────

@dataclass
class RAGASResult:
    """Single evaluation result."""
    question: str
    answer: str
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    answer_correctness: float = 0.0
    # Metadata
    num_contexts: int = 0
    answer_claims_count: int = 0
    supported_claims: int = 0
    latency_ms: float = 0.0
    # Composite
    ragas_score: float = 0.0  # weighted average


@dataclass
class RAGASReport:
    """Aggregate evaluation report across multiple test cases."""
    total_tests: int
    avg_faithfulness: float
    avg_answer_relevancy: float
    avg_context_precision: float
    avg_context_recall: float
    avg_answer_correctness: float
    avg_ragas_score: float
    # Distribution stats
    faithfulness_std: float = 0.0
    answer_relevancy_std: float = 0.0
    context_precision_std: float = 0.0
    context_recall_std: float = 0.0
    # Pass rates
    pass_rate: float = 0.0  # score > 0.7 on all metrics
    results: list[RAGASResult] = field(default_factory=list)


# ── RAGAS Evaluator ─────────────────────────────────────────────────────

class RAGASEvaluator:
    """Evaluate RAG pipeline quality using RAGAS metrics.

    Each metric uses a carefully designed LLM prompt to judge quality.
    The prompts are adapted from the RAGAS paper but implemented without
    the LangChain dependency for simplicity and transparency.

    Usage:
        evaluator = RAGASEvaluator(generator)
        scores = evaluator.evaluate(question, answer, contexts, ground_truth)
    """

    def __init__(self, generator: Any = None) -> None:
        """Initialize with an optional LLM generator for metric calculation.

        If no generator is provided, metrics fall back to heuristic calculations
        (lexical overlap, etc.) — less accurate but still useful for quick checks.
        """
        self._generator = generator

    # ── Main evaluation ───────────────────────────────────────────

    def evaluate(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        ground_truth: str = "",
    ) -> RAGASResult:
        """Calculate all RAGAS metrics for a single Q&A pair.

        Args:
            question: The user's question
            answer: The generated answer
            contexts: Retrieved context chunks (content strings)
            ground_truth: Expected answer (optional, for correctness metric)

        Returns:
            RAGASResult with all metrics
        """
        import time
        start = time.time()

        faithfulness = self._calc_faithfulness(answer, contexts)
        answer_relevancy = self._calc_answer_relevancy(question, answer)
        context_precision = self._calc_context_precision(question, contexts)
        context_recall = self._calc_context_recall(question, contexts, ground_truth)
        answer_correctness = self._calc_answer_correctness(
            answer, ground_truth
        ) if ground_truth else 0.0

        # Weighted composite score
        ragas_score = (
            faithfulness * 0.30 +
            answer_relevancy * 0.20 +
            context_precision * 0.20 +
            context_recall * 0.20 +
            answer_correctness * 0.10
        )

        elapsed = (time.time() - start) * 1000

        return RAGASResult(
            question=question,
            answer=answer,
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy,
            context_precision=context_precision,
            context_recall=context_recall,
            answer_correctness=answer_correctness,
            num_contexts=len(contexts),
            ragas_score=ragas_score,
            latency_ms=elapsed,
        )

    def evaluate_batch(
        self,
        test_cases: list[dict],
    ) -> RAGASReport:
        """Evaluate multiple test cases and produce an aggregate report.

        Args:
            test_cases: List of dicts with keys:
                - question (required)
                - answer (required)
                - contexts (required, list of strings)
                - ground_truth (optional)

        Returns:
            RAGASReport with aggregate statistics
        """
        results: list[RAGASResult] = []
        for tc in test_cases:
            try:
                result = self.evaluate(
                    question=tc["question"],
                    answer=tc["answer"],
                    contexts=tc.get("contexts", []),
                    ground_truth=tc.get("ground_truth", ""),
                )
                results.append(result)
            except Exception as e:
                logger.warning("Evaluation failed for '%s': %s", tc.get("question", "?")[:50], e)

        if not results:
            return RAGASReport(
                total_tests=0,
                avg_faithfulness=0, avg_answer_relevancy=0,
                avg_context_precision=0, avg_context_recall=0,
                avg_answer_correctness=0, avg_ragas_score=0,
            )

        # Aggregate
        n = len(results)
        avg_f = statistics.mean(r.faithfulness for r in results)
        avg_ar = statistics.mean(r.answer_relevancy for r in results)
        avg_cp = statistics.mean(r.context_precision for r in results)
        avg_cr = statistics.mean(r.context_recall for r in results)
        avg_ac = statistics.mean(r.answer_correctness for r in results)
        avg_ragas = statistics.mean(r.ragas_score for r in results)

        # Standard deviations
        try:
            std_f = statistics.stdev(r.faithfulness for r in results) if n > 1 else 0
            std_ar = statistics.stdev(r.answer_relevancy for r in results) if n > 1 else 0
            std_cp = statistics.stdev(r.context_precision for r in results) if n > 1 else 0
            std_cr = statistics.stdev(r.context_recall for r in results) if n > 1 else 0
        except Exception:
            std_f = std_ar = std_cp = std_cr = 0

        # Pass rate: all metrics > 0.7
        pass_count = sum(
            1 for r in results
            if r.faithfulness > 0.7 and r.answer_relevancy > 0.7
            and r.context_precision > 0.7 and r.ragas_score > 0.7
        )
        pass_rate = pass_count / n

        return RAGASReport(
            total_tests=n,
            avg_faithfulness=avg_f,
            avg_answer_relevancy=avg_ar,
            avg_context_precision=avg_cp,
            avg_context_recall=avg_cr,
            avg_answer_correctness=avg_ac,
            avg_ragas_score=avg_ragas,
            faithfulness_std=std_f,
            answer_relevancy_std=std_ar,
            context_precision_std=std_cp,
            context_recall_std=std_cr,
            pass_rate=pass_rate,
            results=results,
        )

    # ── Metric 1: Faithfulness ────────────────────────────────────

    def _calc_faithfulness(
        self, answer: str, contexts: list[str]
    ) -> float:
        """Calculate faithfulness: is the answer grounded in retrieved context?

        Procedure (RAGAS):
            1. Extract atomic claims from the answer
            2. For each claim, check if it's supported by the context
            3. Faithfulness = supported_claims / total_claims

        This is the core RAG metric — it prevents hallucination.
        """
        # Step 1: Extract claims from the answer
        claims = self._extract_claims(answer)
        if not claims:
            return 0.0

        # Step 2: Check each claim against context
        context_text = "\n\n".join(contexts)
        supported = 0

        if self._generator:
            supported = self._llm_check_claims(claims, context_text)
        else:
            supported = self._heuristic_check_claims(claims, context_text)

        return supported / len(claims) if claims else 0.0

    def _extract_claims(self, answer: str) -> list[str]:
        """Extract atomic factual claims from the answer."""
        if self._generator:
            return self._llm_extract_claims(answer)
        return self._heuristic_extract_claims(answer)

    def _llm_extract_claims(self, answer: str) -> list[str]:
        """Use LLM to extract atomic claims."""
        prompt = (
            "从以下回答中提取所有事实性陈述（claims）。每个陈述应该是一个独立的、"
            "可以被验证的简单句子。输出为一个JSON列表。\n\n"
            f"回答：{answer}\n\n"
            '输出格式：["陈述1", "陈述2", ...]\n'
            "Claims:"
        )
        try:
            response = self._generator.generate_raw(prompt).strip()
            # Try to parse as JSON
            claims = self._parse_json_list(response)
            if claims:
                return claims
        except Exception:
            pass

        return self._heuristic_extract_claims(answer)

    def _heuristic_extract_claims(self, answer: str) -> list[str]:
        """Heuristic claim extraction — split by sentence with length filtering."""
        # Split by sentence terminators (Chinese + English)
        sentences = re.split(r'[。！？；\.\!\?\;\n]+', answer)
        claims = []
        for s in sentences:
            s = s.strip()
            # Keep sentences that are substantive (at least 8 Chinese chars or 15 mixed chars)
            chinese_chars = len(re.findall(r'[一-鿿]', s))
            if chinese_chars >= 8 or len(s) >= 20:
                claims.append(s)
        if not claims:
            # Fallback: split by comma or take the whole answer
            claims = [s.strip() for s in re.split(r'[，,\n]', answer) if len(s.strip()) > 15]
        if not claims and len(answer) > 10:
            claims = [answer]
        return claims[:10]

    def _llm_check_claims(
        self, claims: list[str], context: str
    ) -> int:
        """Use LLM to check how many claims are supported by context."""
        claims_text = "\n".join(f"{i+1}. {c}" for i, c in enumerate(claims))
        prompt = (
            "对于以下每个陈述，判断它是否可以从提供的资料中找到依据。\n"
            "只输出数字（被支持的陈述数量），不要其他内容。\n\n"
            f"资料：\n{context[:3000]}\n\n"
            f"陈述：\n{claims_text}\n\n"
            "被支持的陈述数量："
        )
        try:
            response = self._generator.generate_raw(prompt).strip()
            # Extract number
            nums = re.findall(r'\d+', response)
            if nums:
                return min(int(nums[0]), len(claims))
        except Exception:
            pass

        return self._heuristic_check_claims(claims, context)

    def _heuristic_check_claims(
        self, claims: list[str], context: str
    ) -> int:
        """Heuristic claim verification — sliding-window ngram matching.

        Uses character ngrams (2-4 chars) from claims and checks if
        a sufficient portion appears in the context. This is robust
        to different phrasings and doesn't require exact sentence match.
        """
        supported = 0
        for claim in claims:
            # Extract CJK characters only (strip punctuation)
            cjk_only = ''.join(re.findall(r'[一-鿿]', claim))
            if len(cjk_only) < 4:
                # Too short for ngram analysis
                if cjk_only and cjk_only in context:
                    supported += 1
                continue

            # Generate ngrams: 2-char, 3-char, 4-char sliding windows
            ngrams = set()
            for n in (2, 3, 4):
                for i in range(len(cjk_only) - n + 1):
                    ngrams.add(cjk_only[i:i + n])

            if not ngrams:
                continue

            # Count how many ngrams appear in context
            hits = sum(1 for ng in ngrams if ng in context)
            coverage = hits / len(ngrams)

            # Consider claim supported if >30% of ngrams found in context
            # (threshold is lenient because context may phrase things differently)
            if coverage > 0.3:
                supported += 1

        return supported

    # ── Metric 2: Answer Relevancy ─────────────────────────────────

    def _calc_answer_relevancy(self, question: str, answer: str) -> float:
        """Calculate answer relevancy: does the answer address the question?

        Procedure (RAGAS):
            1. Generate N questions from the answer
            2. Calculate cosine similarity between generated questions and original
            3. Answer relevancy = mean similarity

        This penalizes answers that drift off-topic.
        """
        if self._generator:
            return self._llm_answer_relevancy(question, answer)
        return self._heuristic_answer_relevancy(question, answer)

    def _llm_answer_relevancy(self, question: str, answer: str) -> float:
        """LLM-based answer relevancy."""
        prompt = (
            "根据以下回答，生成3个可以用这个回答来回答的问题。\n"
            "输出为JSON列表。\n\n"
            f"回答：{answer}\n\n"
            '输出格式：["问题1", "问题2", "问题3"]\n'
            "生成的问题："
        )
        try:
            response = self._generator.generate_raw(prompt).strip()
            generated_qs = self._parse_json_list(response)
            if not generated_qs:
                return 0.5

            # Calculate semantic similarity between generated Qs and original Q
            # Since we don't have embeddings in the evaluator, use lexical overlap
            # as approximation + LLM judgement
            avg_sim = self._calculate_question_similarity(question, generated_qs)
            return min(1.0, avg_sim)

        except Exception:
            return self._heuristic_answer_relevancy(question, answer)

    def _heuristic_answer_relevancy(self, question: str, answer: str) -> float:
        """Heuristic: ngram overlap + answer quality between question and answer."""
        def ngrams_from_text(text: str, min_len: int = 2, max_len: int = 4) -> set:
            cjk = ''.join(re.findall(r'[一-鿿]', text))
            ngrams = set()
            for n in range(min_len, max_len + 1):
                for i in range(len(cjk) - n + 1):
                    ngrams.add(cjk[i:i + n])
            # Also add English words
            ngrams.update(re.findall(r'[a-zA-Z]{3,}', text.lower()))
            return ngrams

        q_ngrams = ngrams_from_text(question)
        a_ngrams = ngrams_from_text(answer)

        if not q_ngrams:
            return 0.5

        # Jaccard similarity on ngrams
        overlap = len(q_ngrams & a_ngrams) / len(q_ngrams | a_ngrams) if (q_ngrams | a_ngrams) else 0

        # Answer quality factors
        answer_cjk = len(re.findall(r'[一-鿿]', answer))
        if answer_cjk < 15:
            length_score = 0.3  # Too short
        elif answer_cjk < 30:
            length_score = 0.6
        elif answer_cjk > 500:
            length_score = 0.7  # Too verbose
        else:
            length_score = 1.0

        return min(1.0, overlap * 0.6 + length_score * 0.4)

    def _calculate_question_similarity(
        self, original: str, generated: list[str]
    ) -> float:
        """Calculate similarity between original question and generated questions."""
        similarities = []
        o_terms = set(re.findall(r'[一-鿿]{2,}', original))

        for gq in generated:
            g_terms = set(re.findall(r'[一-鿿]{2,}', gq))
            if o_terms and g_terms:
                sim = len(o_terms & g_terms) / max(1, len(o_terms | g_terms))
                similarities.append(sim)

        return statistics.mean(similarities) if similarities else 0.5

    # ── Metric 3: Context Precision ────────────────────────────────

    def _calc_context_precision(
        self, question: str, contexts: list[str]
    ) -> float:
        """Calculate context precision: are retrieved chunks actually relevant?

        Procedure (RAGAS):
            1. For each context chunk, judge if it's relevant to the question
            2. Context precision = Σ(relevant@k / k) / total_relevant

        This measures retrieval signal-to-noise ratio.
        """
        if not contexts:
            return 0.0

        if self._generator:
            return self._llm_context_precision(question, contexts)
        return self._heuristic_context_precision(question, contexts)

    def _llm_context_precision(
        self, question: str, contexts: list[str]
    ) -> float:
        """LLM-based context precision."""
        relevance_scores = []
        for i, ctx in enumerate(contexts[:10]):  # Cap at 10 for cost
            prompt = (
                "判断以下文档片段是否与问题相关。只回答 YES 或 NO。\n\n"
                f"问题：{question}\n\n"
                f"文档片段：{ctx[:500]}\n\n"
                "相关？(YES/NO):"
            )
            try:
                response = self._generator.generate_raw(prompt).strip().upper()
                relevance_scores.append(1.0 if "YES" in response else 0.0)
            except Exception:
                relevance_scores.append(0.5)  # Unknown

        if not relevance_scores:
            return 0.0

        # Precision@k: weight earlier positions more heavily
        weighted = sum(
            rel / (i + 1) for i, rel in enumerate(relevance_scores)
        )
        total_relevant = sum(relevance_scores)
        if total_relevant == 0:
            return 0.0
        return weighted / total_relevant

    def _heuristic_context_precision(
        self, question: str, contexts: list[str]
    ) -> float:
        """Heuristic context precision — ngram relevance with position weighting."""
        # Extract question ngrams (what we're looking for)
        q_cjk = ''.join(re.findall(r'[一-鿿]', question))
        q_ngrams = set()
        for n in (2, 3):
            for i in range(len(q_cjk) - n + 1):
                q_ngrams.add(q_cjk[i:i + n])

        if not q_ngrams:
            return 0.5

        # Check each context for question relevance
        scores = []
        for rank, ctx in enumerate(contexts):
            ctx_cjk = ''.join(re.findall(r'[一-鿿]', ctx))
            if len(ctx_cjk) < 4:
                scores.append(0.0)
                continue

            # What fraction of context ngrams are question-relevant?
            ctx_ngrams = set()
            for n in (2, 3):
                for i in range(len(ctx_cjk) - n + 1):
                    ctx_ngrams.add(ctx_cjk[i:i + n])

            if ctx_ngrams:
                relevance = len(q_ngrams & ctx_ngrams) / len(ctx_ngrams)
                # Position weighting: earlier results matter more
                position_weight = 1.0 / (rank + 1)
                scores.append(relevance * position_weight)

        if scores:
            return sum(scores) / sum(1.0 / (i + 1) for i in range(len(scores)))
        return 0.0

    # ── Metric 4: Context Recall ───────────────────────────────────

    def _calc_context_recall(
        self,
        question: str,
        contexts: list[str],
        ground_truth: str = "",
    ) -> float:
        """Calculate context recall: did we retrieve all necessary info?

        Procedure (RAGAS):
            1. Extract key information points from ground truth
            2. Check if each point can be found in retrieved contexts
            3. Context recall = found_points / total_points

        Requires ground truth for accurate measurement.
        """
        if not contexts or not ground_truth:
            # Without ground truth, estimate from question
            return self._estimate_context_recall(question, contexts)

        if self._generator:
            return self._llm_context_recall(ground_truth, contexts)
        return self._heuristic_context_recall(ground_truth, contexts)

    def _llm_context_recall(
        self, ground_truth: str, contexts: list[str]
    ) -> float:
        """LLM-based context recall."""
        # Extract key information from ground truth
        prompt = (
            "从以下参考答案中提取关键信息点。每个信息点一行，只列出事实性内容。\n\n"
            f"参考答案：{ground_truth}\n\n"
            "关键信息点："
        )
        try:
            response = self._generator.generate_raw(prompt).strip()
            info_points = [
                line.strip().lstrip("-•1234567890. ")
                for line in response.split("\n")
                if len(line.strip()) > 10
            ]
        except Exception:
            info_points = self._heuristic_extract_claims(ground_truth)

        if not info_points:
            return 0.5

        # Check each info point against contexts
        ctx_text = "\n".join(contexts)
        found = 0
        for point in info_points[:8]:  # Cap at 8
            keywords = re.findall(r'[一-鿿]{2,}', point)
            if keywords:
                hits = sum(1 for kw in keywords if kw in ctx_text)
                if hits / len(keywords) > 0.5:
                    found += 1

        return found / len(info_points[:8])

    def _heuristic_context_recall(
        self, ground_truth: str, contexts: list[str]
    ) -> float:
        """Heuristic context recall — ngram coverage of ground truth."""
        # Extract ngrams from ground truth
        gt_cjk = ''.join(re.findall(r'[一-鿿]', ground_truth))
        if len(gt_cjk) < 3:
            return 0.5

        gt_ngrams = set()
        for n in (2, 3, 4):
            for i in range(len(gt_cjk) - n + 1):
                gt_ngrams.add(gt_cjk[i:i + n])

        if not gt_ngrams:
            return 0.5

        # Check coverage in contexts
        ctx_text = "\n".join(contexts)
        found = sum(1 for ng in gt_ngrams if ng in ctx_text)
        return found / len(gt_ngrams)

    def _estimate_context_recall(
        self, question: str, contexts: list[str]
    ) -> float:
        """Estimate context recall without ground truth."""
        # The more diverse the contexts, the higher the likely recall
        if len(contexts) < 2:
            return 0.3
        # Check topic diversity across contexts
        all_terms = set()
        for ctx in contexts:
            all_terms.update(re.findall(r'[一-鿿]{2,}', ctx[:200]))
        # More unique terms suggests better coverage
        diversity = min(1.0, len(all_terms) / 100)
        return diversity * 0.8  # Penalize since uncertain

    # ── Metric 5: Answer Correctness ───────────────────────────────

    def _calc_answer_correctness(
        self, answer: str, ground_truth: str
    ) -> float:
        """Calculate answer correctness: does the answer match ground truth?

        This is the most traditional metric — factual accuracy against
        a known reference answer.
        """
        if not ground_truth:
            return 0.0

        if self._generator:
            return self._llm_correctness(answer, ground_truth)
        return self._heuristic_correctness(answer, ground_truth)

    def _llm_correctness(self, answer: str, ground_truth: str) -> float:
        """LLM-based correctness evaluation."""
        prompt = (
            "比较以下回答与参考答案，给出0-10的分数，表示回答的正确性。\n"
            "10分：完全正确，包含了所有关键信息。\n"
            "0分：完全不正确或无关。\n"
            "只输出数字。\n\n"
            f"参考答案：{ground_truth}\n\n"
            f"待评估回答：{answer}\n\n"
            "分数 (0-10):"
        )
        try:
            response = self._generator.generate_raw(prompt).strip()
            nums = re.findall(r'[\d.]+', response)
            if nums:
                score = float(nums[0])
                return min(1.0, max(0.0, score / 10.0))
        except Exception:
            pass

        return self._heuristic_correctness(answer, ground_truth)

    def _heuristic_correctness(self, answer: str, ground_truth: str) -> float:
        """Heuristic correctness — content overlap."""
        gt_claims = self._heuristic_extract_claims(ground_truth)
        if not gt_claims:
            return 0.5

        scores = []
        for claim in gt_claims:
            keywords = re.findall(r'[一-鿿]{2,}', claim)
            if keywords:
                hits = sum(1 for kw in keywords if kw in answer)
                scores.append(hits / len(keywords))

        return statistics.mean(scores) if scores else 0.0

    # ── Helpers ────────────────────────────────────────────────────

    def _parse_json_list(self, text: str) -> list[str]:
        """Parse a JSON list from LLM output, with error tolerance."""
        # Try direct JSON parse
        try:
            result = json.loads(text)
            if isinstance(result, list):
                return [str(x) for x in result]
        except json.JSONDecodeError:
            pass

        # Try to extract array from text
        match = re.search(r'\[.*\]', text, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group())
                if isinstance(result, list):
                    return [str(x) for x in result]
            except json.JSONDecodeError:
                pass

        # Fallback: split by newlines and clean
        lines = [
            line.strip().lstrip("-•1234567890. \"'")
            for line in text.split("\n")
            if len(line.strip()) > 5
        ]
        return lines[:10]

    # ── Report export ──────────────────────────────────────────────

    def export_report(self, report: RAGASReport, path: str | Path) -> None:
        """Export evaluation report to JSON."""
        data = {
            "total_tests": report.total_tests,
            "metrics": {
                "faithfulness": {
                    "mean": report.avg_faithfulness,
                    "std": report.faithfulness_std,
                },
                "answer_relevancy": {
                    "mean": report.avg_answer_relevancy,
                    "std": report.answer_relevancy_std,
                },
                "context_precision": {
                    "mean": report.avg_context_precision,
                    "std": report.context_precision_std,
                },
                "context_recall": {
                    "mean": report.avg_context_recall,
                    "std": report.context_recall_std,
                },
                "answer_correctness": {
                    "mean": report.avg_answer_correctness,
                },
                "ragas_composite": {
                    "mean": report.avg_ragas_score,
                },
            },
            "pass_rate": report.pass_rate,
            "sample_details": [
                {
                    "question": r.question[:200],
                    "faithfulness": r.faithfulness,
                    "answer_relevancy": r.answer_relevancy,
                    "context_precision": r.context_precision,
                    "context_recall": r.context_recall,
                    "ragas_score": r.ragas_score,
                }
                for r in report.results[:10]
            ],
        }
        Path(path).write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("RAGAS report exported to %s", path)

    def print_report(self, report: RAGASReport) -> None:
        """Pretty-print a RAGAS report."""
        print(f"""
╔══════════════════════════════════════════════════════════╗
║             RAGAS Evaluation Report                      ║
╠══════════════════════════════════════════════════════════╣
║  Total Tests:        {report.total_tests:>5}                              ║
║  Pass Rate (>0.7):   {report.pass_rate:>5.1%}                            ║
╠══════════════════════════════════════════════════════════╣
║  Metric              │  Mean  │  Std   │ Grade          ║
╠══════════════════════════════════════════════════════════╣
║  Faithfulness        │ {report.avg_faithfulness:>5.3f} │ {report.faithfulness_std:>5.3f} │ {_grade(report.avg_faithfulness):<15} ║
║  Answer Relevancy    │ {report.avg_answer_relevancy:>5.3f} │ {report.answer_relevancy_std:>5.3f} │ {_grade(report.avg_answer_relevancy):<15} ║
║  Context Precision   │ {report.avg_context_precision:>5.3f} │ {report.context_precision_std:>5.3f} │ {_grade(report.avg_context_precision):<15} ║
║  Context Recall      │ {report.avg_context_recall:>5.3f} │ {report.context_recall_std:>5.3f} │ {_grade(report.avg_context_recall):<15} ║
║  Answer Correctness  │ {report.avg_answer_correctness:>5.3f} │   -   │ {_grade(report.avg_answer_correctness):<15} ║
╠══════════════════════════════════════════════════════════╣
║  ★ RAGAS Composite   │ {report.avg_ragas_score:>5.3f} │       │ {_grade(report.avg_ragas_score):<15} ║
╚══════════════════════════════════════════════════════════╝
""")


def _grade(score: float) -> str:
    """Convert a 0-1 score to a grade label."""
    if score >= 0.9:
        return "⭐⭐⭐ Excellent"
    elif score >= 0.8:
        return "⭐⭐  Good"
    elif score >= 0.7:
        return "⭐   Fair"
    elif score >= 0.5:
        return "⚠   Marginal"
    else:
        return "❌  Poor"
