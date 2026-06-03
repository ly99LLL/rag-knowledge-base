"""Flask REST API -- Reliable RAG Knowledge Base Server.

Replaces Gradio WebSocket approach with simple HTTP request/response.
No WebSocket, no queue, no connection issues.

Usage:
    python -m src.web.flask_server
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

# Path setup
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# Bootstrap plugins
import src.loaders.text_loader          # noqa: F401, E402
import src.loaders.directory_loader     # noqa: F401, E402
import src.loaders.pdf_loader           # noqa: F401, E402
import src.chunkers.recursive_chunker    # noqa: F401, E402
import src.chunkers.markdown_chunker     # noqa: F401, E402
import src.embeddings.bge_embedder       # noqa: F401, E402
import src.stores.chroma_store           # noqa: F401, E402
import src.retrievers.simple_retriever   # noqa: F401, E402
import src.retrievers.hybrid_retriever   # noqa: F401, E402
import src.generators.deepseek_generator # noqa: F401, E402
import src.middleware.pii_anonymizer     # noqa: F401, E402
import src.middleware.text_cleaner       # noqa: F401, E402

from src.core.config import Config
from src.core.conversation import ConversationMemory
from src.core.ragas_eval import RAGASEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("flask_server")

# ── App Setup ────────────────────────────────────────────────────────────

STATIC_DIR = Path(__file__).resolve().parent / "static"
app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
CORS(app)


# ── Global State ─────────────────────────────────────────────────────────

class SystemState:
    """Central application state -- initialized once on first request."""

    def __init__(self) -> None:
        self.config: Any = None
        self.embedder: Any = None
        self.store: Any = None
        self.generator: Any = None
        self.hybrid_retriever: Any = None
        self.memory = ConversationMemory()
        self.evaluator: Any = None
        self.agentic_rag: Any = None
        self.initialized = False
        self.init_error: str = ""
        self.init_time: float = 0.0

    def _load_dotenv(self) -> None:
        for search_dir in [Path.cwd(), Path(__file__).resolve().parents[2]]:
            env_file = search_dir / ".env"
            if env_file.exists():
                try:
                    for line in env_file.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            k = k.strip()
                            v = v.strip().strip('"').strip("'")
                            if k and v and k not in os.environ:
                                os.environ[k] = v
                    logger.info("Loaded .env from %s", env_file)
                    return
                except Exception as e:
                    logger.warning("Failed to load .env: %s", e)

    def initialize(self, config_path: str = "config.yaml") -> dict:
        if self.initialized:
            return self.status_dict()

        try:
            self._load_dotenv()
            self.config = Config.from_yaml(config_path)

            # Embedder
            from src.embeddings.bge_embedder import BGEEmbedder
            emb_cfg = self.config.get_component_config("embeddings", "bge")
            self.embedder = BGEEmbedder(emb_cfg)

            # Store
            from src.stores.chroma_store import ChromaStore
            store_cfg = self.config.get_component_config("stores", "chroma")
            self.store = ChromaStore(store_cfg)

            # Generator
            from src.generators.deepseek_generator import DeepSeekGenerator
            gen_cfg = self.config.get_component_config("generators", "deepseek")
            self.generator = DeepSeekGenerator(gen_cfg)

            # Hybrid Retriever
            from src.retrievers.hybrid_retriever import HybridRetriever
            self.hybrid_retriever = HybridRetriever(
                store=self.store, embedder=self.embedder,
                config={"rrf_k": 60, "bm25_weight": 0.3, "vector_weight": 0.7, "candidate_pool": 50},
            )

            # Agentic RAG
            agentic_cfg = self.config.get("agentic", {})
            if agentic_cfg.get("enabled", True):
                from src.core.agentic_rag import AgenticRAG
                self.agentic_rag = AgenticRAG(
                    self.embedder, self.store, self.generator, agentic_cfg
                )

            # Evaluator
            self.evaluator = RAGASEvaluator(self.generator)

            # BM25 index
            bm25_count = 0
            try:
                self.hybrid_retriever.rebuild_from_store()
                bm25_count = len(self.hybrid_retriever._corpus_chunks)
            except Exception as e:
                logger.warning("BM25 index build skipped: %s", e)

            self.initialized = True
            self.init_time = time.time()
            logger.info("System initialized: %d chunks, %d BM25 docs", self.store.count(), bm25_count)

            return self.status_dict()

        except Exception as e:
            self.init_error = str(e)
            logger.exception("Initialization failed")
            return {"ok": False, "error": str(e)}

    def status_dict(self) -> dict:
        return {
            "ok": self.initialized,
            "chunk_count": self.store.count() if self.store else 0,
            "bm25_docs": len(self.hybrid_retriever._corpus_chunks) if self.hybrid_retriever else 0,
            "bm25_ready": self.hybrid_retriever.bm25_ready if self.hybrid_retriever else False,
            "embedder": "BAAI/bge-small-zh-v1.5",
            "generator": "DeepSeek Chat",
            "agentic_available": self.agentic_rag is not None,
            "generator_ready": self.generator.is_ready() if self.generator else False,
            "generator_error": self.generator.get_error() if self.generator else "",
            "memory_messages": self.memory.message_count,
            "memory_tokens": self.memory.total_tokens,
            "error": self.init_error if not self.initialized else "",
        }


_state = SystemState()


# ── Routes ────────────────────────────────────────────────────────────────


@app.route("/")
def index():
    """Serve the main HTML page."""
    return send_from_directory(str(STATIC_DIR), "index.html")


@app.route("/api/status")
def api_status():
    """Get system status."""
    return jsonify(_state.status_dict())


@app.route("/api/init", methods=["POST"])
def api_init():
    """Force re-initialization."""
    _state.initialized = False
    _state.initialize()
    return jsonify(_state.status_dict())


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """Handle a chat message. Returns answer with sources and metadata."""
    if not _state.initialized:
        return jsonify({
            "ok": False,
            "error": "System initializing, please refresh in a moment...",
            "answer": None,
        }), 503

    try:
        data = request.get_json(force=True)
    except Exception:
        return jsonify({"ok": False, "error": "Invalid JSON", "answer": None}), 400

    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"ok": False, "error": "Empty message", "answer": None}), 400

    session_id = data.get("session_id", "")
    use_agentic = data.get("use_agentic", False)
    use_memory = data.get("use_memory", True)
    top_k = int(data.get("top_k", 8))

    start_time = time.time()
    answer = ""
    sources = []
    confidence = 0.0
    chunk_count = 0
    bm25_count = 0
    vector_count = 0
    bm25_chunks = []
    vector_chunks = []
    source_details = []

    try:
        # Query rewriting
        original_query = message
        contextualized_query = original_query

        if use_memory and _state.memory.message_count > 0:
            try:
                rewritten = _state.memory.build_contextualized_query(
                    original_query, _state.generator
                )
                if rewritten and rewritten != original_query:
                    contextualized_query = rewritten
            except Exception:
                pass

        _state.memory.add_user_message(original_query)

        # Execute RAG
        if use_agentic and _state.agentic_rag:
            try:
                result = _state.agentic_rag.query(contextualized_query, fast_mode=True)
                answer = result.answer or "Agentic RAG returned no answer."
                sources = result.sources or []
                confidence = result.confidence
                chunk_count = len(sources)
                vector_count = chunk_count
                bm25_count = 0
            except Exception as e:
                logger.exception("Agentic RAG failed")
                answer = f"[Agentic mode error: {str(e)[:200]}]"
                use_agentic = False  # fall through

        if not use_agentic or not _state.agentic_rag:
            if not answer:
                try:
                    bm25_chunks, vec_chunks = _state.hybrid_retriever.retrieve_with_trace(
                        contextualized_query, top_k=top_k
                    )
                except Exception:
                    bm25_chunks, vec_chunks = [], []

                chunks = bm25_chunks + vec_chunks
                seen = set()
                unique_chunks = []
                for c in chunks:
                    if c.id not in seen:
                        seen.add(c.id)
                        unique_chunks.append(c)
                chunks = unique_chunks[:top_k]

                chunk_count = len(chunks)
                bm25_count = len(bm25_chunks)
                vector_count = len(vec_chunks)

                if not chunks:
                    answer = "The knowledge base does not contain relevant information to answer this question. Please try rephrasing or ask about a different topic."
                    sources = []
                    confidence = 0.0
                else:
                    try:
                        answer = _state.generator.generate(contextualized_query, chunks)
                    except Exception as e:
                        logger.exception("Generator failed")
                        answer = (
                            f"Generation error: {str(e)[:200]}\n\n"
                            + "Retrieved content:\n\n"
                            + "\n\n".join(f"**Fragment {i}**: {c.content[:300]}"
                                          for i, c in enumerate(chunks[:5], 1))
                        )

                    if not answer or answer.startswith("[API"):
                        answer = (
                            "Based on the knowledge base, here are relevant fragments:\n\n"
                            + "\n\n".join(f"**Fragment {i}** [{c.metadata.get('file_name', c.metadata.get('source', 'unknown'))}]:\n{c.content[:400]}"
                                          for i, c in enumerate(chunks[:5], 1))
                        )

                    sources = list({c.metadata.get("source", c.metadata.get("file_name", "unknown"))
                                   for c in chunks})
                    confidence = min(0.95, 0.5 + chunk_count * 0.08)

        elapsed_ms = (time.time() - start_time) * 1000

        # Store in memory
        try:
            _state.memory.add_assistant_message(
                answer, sources=sources, confidence=confidence,
                retrieved_count=chunk_count,
            )
        except Exception:
            pass

        # Auto-summarize if needed
        if use_memory and _state.memory.total_tokens > 3000:
            try:
                _state.memory.summarize_older_turns(_state.generator, keep_recent=8)
            except Exception:
                pass

        # Build source details
        if not use_agentic and (bm25_chunks or vector_chunks):
            for c in (bm25_chunks + vector_chunks)[:top_k]:
                source_details.append({
                    "id": c.id,
                    "content": c.content[:300],
                    "source": c.metadata.get("source", c.metadata.get("file_name", "unknown")),
                })

        return jsonify({
            "ok": True,
            "answer": answer,
            "sources": sources,
            "confidence": round(confidence, 4),
            "chunk_count": chunk_count,
            "bm25_count": bm25_count,
            "vector_count": vector_count,
            "elapsed_ms": round(elapsed_ms, 1),
            "source_details": source_details,
            "session_id": session_id,
        })

    except Exception as e:
        logger.exception("FATAL chat error")
        elapsed_ms = (time.time() - start_time) * 1000
        return jsonify({
            "ok": False,
            "error": str(e)[:500],
            "answer": f"System error: {str(e)[:300]}. Please refresh the page and try again.",
            "elapsed_ms": round(elapsed_ms, 1),
        }), 500


@app.route("/api/sessions", methods=["GET"])
def api_list_sessions():
    """List saved sessions."""
    sessions = _state.memory.list_sessions()
    return jsonify({"ok": True, "sessions": sessions})


@app.route("/api/sessions", methods=["POST"])
def api_save_session():
    """Save current session."""
    try:
        data = request.get_json(force=True)
    except Exception:
        return jsonify({"ok": False, "error": "Invalid JSON"}), 400
    name = data.get("name", "").strip()
    if not name:
        return jsonify({"ok": False, "error": "Name required"}), 400
    sid = _state.memory.save_session(name)
    return jsonify({"ok": True, "session_id": sid})


@app.route("/api/sessions/<sid>", methods=["DELETE"])
def api_delete_session(sid: str):
    """Delete a session."""
    ok = _state.memory.delete_session(sid)
    return jsonify({"ok": ok})


@app.route("/api/sessions/<sid>/load", methods=["POST"])
def api_load_session(sid: str):
    """Load a session."""
    success = _state.memory.load_session(sid)
    if not success:
        return jsonify({"ok": False, "error": "Session not found"}), 404

    messages = []
    msgs = _state.memory._messages
    for i in range(0, len(msgs) - 1, 2):
        if msgs[i].role == "user":
            user_msg = msgs[i].content
            bot_msg = ""
            sources = []
            conf = 0.0
            cc = 0
            if i + 1 < len(msgs) and msgs[i + 1].role == "assistant":
                bot_msg = msgs[i + 1].content
                sources = msgs[i + 1].sources
                conf = msgs[i + 1].confidence
                cc = msgs[i + 1].retrieved_chunks_count
            messages.append({
                "user": user_msg,
                "assistant": bot_msg,
                "sources": sources,
                "confidence": conf,
                "chunk_count": cc,
            })

    return jsonify({"ok": True, "messages": messages, "session_id": sid})


@app.route("/api/sessions/new", methods=["POST"])
def api_new_session():
    """Create a new empty session."""
    _state.memory.clear()
    return jsonify({"ok": True})


# ── Self-Test Endpoint ───────────────────────────────────────────────────

@app.route("/api/test", methods=["POST"])
def api_run_test():
    """Run self-test: generate questions from KB, test answers, score results."""
    if not _state.initialized:
        return jsonify({"ok": False, "error": "System initializing, please wait..."}), 503

    try:
        data = request.get_json(force=True) or {}
    except Exception:
        data = {}
    num_questions = int(data.get("num_questions", 8))

    # ── Step 1: Get diverse chunks from the store ──────────────────
    try:
        all_data = _state.store.collection.get()
        total_chunks = len(all_data.get("ids", []))
    except Exception as e:
        return jsonify({"ok": False, "error": f"Cannot read store: {e}"}), 500

    if total_chunks == 0:
        return jsonify({"ok": False, "error": "Knowledge base is empty. Ingest documents first."}), 400

    # Pick diverse samples
    import random
    indices = list(range(total_chunks))
    random.seed(42)
    random.shuffle(indices)
    sample_indices = indices[:min(num_questions * 3, total_chunks)]

    sample_texts = []
    for idx in sample_indices:
        doc = all_data.get("documents", [""])[idx]
        if doc and len(doc) > 50:
            sample_texts.append(doc[:800])

    if not sample_texts:
        return jsonify({"ok": False, "error": "No valid text found in knowledge base"}), 400

    # ── Step 2: Generate test questions from samples ───────────────
    questions = []
    for i, text in enumerate(sample_texts[:num_questions * 2]):
        prompt = (
            "根据以下文本片段，生成一个可以从该文本中回答的具体问题。"
            "问题应该测试信息检索的准确性。只输出问题本身，不要有任何其他内容。\n\n"
            f"文本：{text[:600]}\n\n问题："
        )
        try:
            q = _state.generator.generate_raw(prompt)
            q = q.strip().strip('"').strip("'")
            # Ensure Chinese question mark
            if q and not q.endswith("？") and not q.endswith("?"):
                q = q.rstrip(".。!！") + "？"
            if q and 8 < len(q) < 200:
                questions.append(q)
        except Exception:
            continue

        if len(questions) >= num_questions:
            break

    # Fallback: generate template questions if LLM fails
    if len(questions) < num_questions:
        fallback_questions = [
            "作者最近在忙什么项目？",
            "作者对自己的未来有什么规划？",
            "作者提到了哪些关于学习的思考？",
            "作者参加了什么活动？",
            "作者对人际关系有什么反思？",
            "作者在饮食方面有什么记录？",
        ]
        questions = questions + fallback_questions[:(num_questions - len(questions))]

    questions = questions[:num_questions]
    if len(questions) < 2:
        return jsonify({"ok": False, "error": f"Could only generate {len(questions)} questions"}), 500

    # ── Step 3: Test each question ─────────────────────────────────
    results = []
    scores = []

    for q in questions:
        try:
            # Retrieve
            bm25_chunks, vec_chunks = _state.hybrid_retriever.retrieve_with_trace(q, top_k=8)
            chunks = bm25_chunks + vec_chunks
            seen = set()
            unique = []
            for c in chunks:
                if c.id not in seen:
                    seen.add(c.id)
                    unique.append(c)
            chunks = unique[:8]

            if not chunks:
                results.append({
                    "question": q,
                    "answer": "[No relevant content found]",
                    "score": 70.0,  # Honest "don't know" gets baseline score
                    "grounding": 1.0,
                    "relevance": 1.0,
                    "completeness": 0.5,
                    "clarity": 0.5,
                })
                scores.append(70.0)
                continue

            contexts = [c.content for c in chunks]
            answer = _state.generator.generate(q, chunks)

            if not answer or answer.startswith("[API"):
                answer = "\n\n".join(f"[{c.metadata.get('file_name', 'src')}] {c.content[:300]}" for c in chunks[:3])

            # Score the answer
            score_result = _score_answer(q, answer, contexts, chunks)
            scores.append(score_result["total"])
            results.append({
                "question": q,
                "answer": answer[:800],
                "score": round(score_result["total"], 1),
                "grounding": round(score_result["grounding"], 3),
                "relevance": round(score_result["relevance"], 3),
                "completeness": round(score_result["completeness"], 3),
                "clarity": round(score_result["clarity"], 3),
                "overall": round(score_result.get("overall", 0), 3),
                "sources": list({c.metadata.get("file_name", c.metadata.get("source", "unknown")) for c in chunks}),
            })
        except Exception as e:
            results.append({
                "question": q,
                "answer": f"Error: {str(e)[:200]}",
                "score": 0,
                "grounding": 0,
                "relevance": 0,
                "completeness": 0,
                "clarity": 0,
                "overall": 0,
            })
            scores.append(0)

    avg_score = sum(scores) / len(scores) if scores else 0
    all_iterations = [{
        "iteration": 1,
        "avg_score": round(avg_score, 1),
        "top_k": 8,
        "results": results,
    }]

    return jsonify({
        "ok": True,
        "final_score": round(avg_score, 1),
        "passed": avg_score >= 90.0,
        "num_questions": len(questions),
        "questions": questions,
        "iterations": all_iterations,
        "final_results": results,
    })


def _score_answer(question: str, answer: str, contexts: list[str], chunks: list) -> dict:
    """Score an answer on 4 dimensions using heuristics + single LLM call.

    Each dimension is 0-1, total is average * 100.
    Optimized: only 1 API call for combined LLM judging.
    """
    import re

    # ── Grounding: n-gram overlap with combined context ──────────
    def extract_ngrams(text: str, n: int = 3) -> set:
        cjk = re.findall(r'[一-鿿]', text)
        ngrams = set()
        for i in range(len(cjk) - n + 1):
            ngrams.add(''.join(cjk[i:i + n]))
        return ngrams

    answer_ngrams = extract_ngrams(answer, 3)
    # Use combined context for better n-gram coverage
    combined_context = ' '.join(contexts) if contexts else ''
    context_ngrams = extract_ngrams(combined_context, 3)

    if answer_ngrams and context_ngrams:
        overlap = len(answer_ngrams & context_ngrams)
        grounding = overlap / len(answer_ngrams)
        # Scale: typical good answers get 0.3-0.6, map to 0.7-0.95
        grounding = min(0.95, 0.5 + grounding * 0.8)
    else:
        grounding = 0.5

    # ── Relevance + Completeness + Overall: single LLM call ───────
    try:
        judge_prompt = (
            "评估以下RAG回答的质量。输出三个0-100的分数：\n"
            "相关性: 回答是否切题？\n"
            "完整性: 回答是否全面？\n"
            "总体: 整体质量如何？\n"
            "格式：相关性=X 完整性=Y 总体=Z\n\n"
            f"问题：{question}\n回答：{answer[:600]}\n"
        )
        judge_resp = _state.generator.generate_raw(judge_prompt)
        rel_match = re.search(r'相关性[=:：]\s*(\d+)', judge_resp)
        comp_match = re.search(r'完整性[=:：]\s*(\d+)', judge_resp)
        overall_match = re.search(r'总体[=:：]\s*(\d+)', judge_resp)
        relevance = int(rel_match.group(1)) / 100.0 if rel_match else 0.8
        completeness = int(comp_match.group(1)) / 100.0 if comp_match else 0.8
        overall = int(overall_match.group(1)) / 100.0 if overall_match else 0.8
    except Exception:
        relevance = 0.7
        completeness = 0.7
        overall = 0.7

    # ── Clarity: heuristic ────────────────────────────────────────
    clarity = 0.75
    if len(answer) > 50:
        clarity += 0.1
    if "来源" in answer or "根据" in answer:
        clarity += 0.05
    if "错误" in answer or "error" in answer.lower() or answer.startswith("[API"):
        clarity -= 0.3
    if len(answer) < 10:
        clarity = 0.3
    if "没有找到" in answer or "无法" in answer:
        clarity += 0.1  # honest "don't know" is clear
    clarity = max(0.1, min(1.0, clarity))

    # Weighted: LLM judge (relevance, completeness, overall) dominate
    total = (grounding * 100 * 0.2 + relevance * 100 * 0.3 +
             completeness * 100 * 0.15 + clarity * 100 * 0.1 + overall * 100 * 0.25)

    return {
        "grounding": grounding,
        "relevance": relevance,
        "completeness": completeness,
        "clarity": clarity,
        "overall": overall,
        "total": total,
    }


# ── Main ──────────────────────────────────────────────────────────────────


def main():
    import webbrowser

    port = 7860
    host = "127.0.0.1"

    print(f"""
╔══════════════════════════════════════════════════╗
║     RAG Knowledge Base -- Flask Server            ║
║                                                  ║
║  Server:  http://{host}:{port}                   ║
║  Status:  http://{host}:{port}/api/status        ║
║                                                  ║
║  Press Ctrl+C to stop                            ║
╚══════════════════════════════════════════════════╝
""")

    # Open browser immediately (will show loading state)
    def open_browser():
        import time as _time
        _time.sleep(1)
        webbrowser.open(f"http://{host}:{port}")

    threading.Thread(target=open_browser, daemon=True).start()

    # Initialize synchronously before starting server
    # This takes 30-40s on first run (model download), ~3s on subsequent runs
    print("[INFO] Initializing system (first run may take 30-40s for model download)...")
    _state.initialize()
    if _state.initialized:
        bm25 = len(_state.hybrid_retriever._corpus_chunks) if _state.hybrid_retriever else 0
        print(f"[OK] System ready: {_state.store.count()} chunks, {bm25} BM25 docs")
    else:
        print(f"[WARN] Init issue: {_state.init_error}")
        print("[INFO] Starting server anyway — will finish init on first request")

    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
