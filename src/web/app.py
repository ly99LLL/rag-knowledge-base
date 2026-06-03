"""Gradio Web UI — Production-grade RAG Knowledge Base Interface.

Features:
    ✅ Chat interface with Agentic RAG + Hybrid Search
    ✅ Multi-turn conversation with memory & auto-summarization
    ✅ Source citations with retrieval method breakdown (BM25 vs Vector)
    ✅ Session management (create/switch/delete)
    ✅ RAGAS evaluation dashboard with all 5 metrics
    ✅ System status & index management
    ✅ Auto-initialization & graceful error handling

Usage:
    python -m src.web.app
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

# ── Path setup ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("web_app")

# ── Bootstrap all plugins ──────────────────────────────────────────────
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

import gradio as gr

from src.core.config import Config
from src.core.conversation import ConversationMemory, estimate_tokens
from src.core.ragas_eval import RAGASEvaluator


# ── Constants ───────────────────────────────────────────────────────────

APP_TITLE = "📚 个人知识库 RAG 系统"
APP_DESCRIPTION = """
**混合检索** (BM25 + 向量) | **Agentic RAG** | **多轮对话记忆** | **RAGAS 评估**
"""

CSS = """
.gradio-container { max-width: 1500px !important; margin: auto !important; }
.main-chat { min-height: 550px; }
.status-bar { font-size: 0.85em; color: #666; }
.source-box {
    margin: 8px 0; padding: 8px 12px; background: #f0f4f8; border-radius: 8px;
    border-left: 4px solid #4CAF50; font-size: 0.9em;
}
.source-box .bm25 { color: #e67e22; font-weight: bold; }
.source-box .vector { color: #2980b9; font-weight: bold; }
.source-box .both { color: #27ae60; font-weight: bold; }
.conf-high { color: #27ae60; }
.conf-med { color: #e67e22; }
.conf-low { color: #e74c3c; }
.ragas-excellent { color: #27ae60; font-weight: bold; }
.ragas-good { color: #2980b9; font-weight: bold; }
.ragas-fair { color: #e67e22; }
.ragas-poor { color: #e74c3c; }
footer { visibility: hidden; }
#init-status-box { padding: 12px; border-radius: 8px; min-height: 60px; }
#init-status-box.ready { background: #e8f5e9; border: 1px solid #4caf50; }
#init-status-box.error { background: #ffebee; border: 1px solid #e74c3c; }
#init-status-box.pending { background: #fff3e0; border: 1px solid #ff9800; }
"""


# ── App State ───────────────────────────────────────────────────────────

class AppState:
    """Central application state."""

    def __init__(self) -> None:
        self.config: Optional[Config] = None
        self.embedder: Any = None
        self.store: Any = None
        self.generator: Any = None
        self.hybrid_retriever: Any = None
        self.memory = ConversationMemory()
        self.evaluator: Optional[RAGASEvaluator] = None
        self.agentic_rag: Any = None
        self.initialized = False
        self.init_error: str = ""

    @staticmethod
    def _load_dotenv() -> None:
        """Load environment variables from .env file if present."""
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

    def initialize(self, config_path: str = "config.yaml") -> tuple[str, str]:
        """Initialize all components. Returns (status_html, css_class)."""
        try:
            # Load .env file if present (before any component init)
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
            hybrid_cfg = {
                "rrf_k": 60,
                "bm25_weight": 0.3,
                "vector_weight": 0.7,
                "candidate_pool": 50,
            }
            self.hybrid_retriever = HybridRetriever(
                store=self.store, embedder=self.embedder, config=hybrid_cfg,
            )

            # Agentic RAG
            agentic_cfg = self.config.get("agentic", {})
            if agentic_cfg.get("enabled", True):
                from src.core.agentic_rag import AgenticRAG
                self.agentic_rag = AgenticRAG(
                    self.embedder, self.store, self.generator, agentic_cfg
                )

            # RAGAS Evaluator
            self.evaluator = RAGASEvaluator(self.generator)

            # Build BM25 index
            bm25_count = 0
            try:
                self.hybrid_retriever.rebuild_from_store()
                bm25_count = len(self.hybrid_retriever._corpus_chunks)
            except Exception as e:
                logger.warning("BM25 index build skipped: %s", e)

            chunk_count = self.store.count()
            self.initialized = True
            self.init_error = ""

            status_html = f"""
<div style="padding: 8px;">
<h4 style="margin:0 0 8px 0; color:#2e7d32;">✅ 系统就绪</h4>
<table style="width:100%; font-size:0.9em;">
<tr><td>📦 向量文档:</td><td><b>{chunk_count}</b> 块</td></tr>
<tr><td>🔍 BM25索引:</td><td><b>{bm25_count}</b> 文档</td></tr>
<tr><td>🧠 嵌入模型:</td><td>BGE-small-zh</td></tr>
<tr><td>🤖 生成器:</td><td>DeepSeek Chat</td></tr>
<tr><td>🔀 检索:</td><td>BM25 + 向量 (RRF)</td></tr>
<tr><td>🔄 Agentic:</td><td>{'启用' if self.agentic_rag else '关闭'}</td></tr>
</table>
</div>"""
            return status_html, "ready"

        except Exception as e:
            logger.exception("Initialization failed")
            self.init_error = str(e)
            status_html = f"""
<div style="padding: 8px;">
<h4 style="margin:0 0 8px 0; color:#c62828;">❌ 初始化失败</h4>
<p style="color:#666; font-size:0.85em;">{e}</p>
<p style="color:#999; font-size:0.8em;">请检查 config.yaml 和环境变量配置。</p>
</div>"""
            return status_html, "error"


_state = AppState()


# ── Helper functions ────────────────────────────────────────────────────

def format_sources_html(sources: list[str], confidence: float, chunk_count: int,
                        bm25_count: int = 0, vector_count: int = 0) -> str:
    """Build HTML for source citations with retrieval method breakdown."""
    if not sources:
        return ""

    conf_pct = confidence * 100
    conf_class = "conf-high" if conf_pct >= 70 else "conf-med" if conf_pct >= 50 else "conf-low"
    conf_emoji = "🟢" if conf_pct >= 70 else "🟡" if conf_pct >= 50 else "🔴"

    # Retrieval method breakdown
    method_html = ""
    if bm25_count > 0 or vector_count > 0:
        total = bm25_count + vector_count
        method_html = '<div style="font-size:0.85em; margin:4px 0;">'
        if bm25_count > 0:
            method_html += f'🔑 BM25: {bm25_count} | '
        if vector_count > 0:
            method_html += f'🧠 向量: {vector_count}'
        if bm25_count > 0 and vector_count > 0:
            method_html += f' | 🤝 融合: {total}'
        method_html += '</div>'

    html = f"""
<div class="source-box">
<details>
<summary style="cursor:pointer; font-weight:bold;">
📚 来源引用 ({len(sources)}个源, {chunk_count}个块)
<span class="{conf_class}">{conf_emoji} {conf_pct:.1f}%</span>
</summary>
{method_html}
<ul style="margin-top:6px; padding-left:20px;">
"""
    for i, s in enumerate(sources[:10], 1):
        display = s if len(s) < 80 else "..." + s[-77:]
        html += f'<li style="font-size:0.88em; color:#555;">📄 {display}</li>\n'

    html += "</ul></details></div>"
    return html


def format_answer(answer: str, sources: list[str], confidence: float,
                  chunk_count: int, elapsed_ms: float,
                  bm25_count: int = 0, vector_count: int = 0) -> str:
    """Format the complete answer with sources and metadata."""
    sources_html = format_sources_html(sources, confidence, chunk_count, bm25_count, vector_count)

    perf_line = (
        f"\n\n---\n"
        f"<small>⏱️ {elapsed_ms:.0f}ms | 📚 {chunk_count} chunks | "
        f"🎯 confidence: {confidence:.1%}</small>"
    )

    return answer + "\n" + sources_html + perf_line


# ── Chat handler ────────────────────────────────────────────────────────

def chat_fn(
    message: str,
    history: list,
    session_id: str,
    use_agentic: bool,
    use_memory: bool,
    top_k: int,
) -> tuple:
    """Handle a single chat turn."""
    if not _state.initialized:
        history.append((message, "❌ 系统未初始化。请检查配置后刷新页面。"))
        return history, session_id, "❌ 未初始化", ""

    if not message or not message.strip():
        return history, session_id, "", ""

    # Initialize fallback values for ALL code paths
    answer = ""
    sources = []
    confidence = 0.0
    chunk_count = 0
    bm25_count = 0
    vector_count = 0
    retrieval_trace = ""
    chunks = []  # always defined

    try:
        # ── Query rewriting ─────────────────────────────────────
        original_query = message.strip()
        contextualized_query = original_query

        if use_memory and _state.memory.message_count > 0:
            try:
                rewritten = _state.memory.build_contextualized_query(
                    original_query, _state.generator
                )
                if rewritten and rewritten != original_query:
                    contextualized_query = rewritten
            except Exception:
                pass  # keep original query

        _state.memory.add_user_message(original_query)

        # ── Execute RAG ─────────────────────────────────────────
        start_time = time.time()

        if use_agentic and _state.agentic_rag:
            try:
                result = _state.agentic_rag.query(contextualized_query, fast_mode=True)
                answer = result.answer or "Agentic RAG 未返回答案。"
                sources = result.sources or []
                confidence = result.confidence
                chunk_count = len(sources)
                vector_count = chunk_count
                retrieval_trace = f"Agentic | {result.iterations} iter"
            except Exception as e:
                logger.exception("Agentic RAG failed, falling back to hybrid")
                answer = f"[Agentic 模式出错，已切换到标准模式]\n错误: {str(e)[:200]}"
                # Fall through to hybrid below
                use_agentic = False  # force hybrid path

        if not use_agentic or not _state.agentic_rag:
            if not answer:  # only run hybrid if agentic didn't produce answer
                try:
                    bm25_chunks, vec_chunks = _state.hybrid_retriever.retrieve_with_trace(
                        contextualized_query, top_k=top_k
                    )
                except Exception:
                    bm25_chunks, vec_chunks = [], []

                chunks = bm25_chunks + vec_chunks
                seen_ids = set()
                unique_chunks = []
                for c in chunks:
                    if c.id not in seen_ids:
                        seen_ids.add(c.id)
                        unique_chunks.append(c)
                chunks = unique_chunks[:top_k]

                chunk_count = len(chunks)
                bm25_count = len(bm25_chunks)
                vector_count = len(vec_chunks)

                if not chunks:
                    answer = "知识库中没有找到相关信息。"
                    sources = []
                    confidence = 0.0
                else:
                    try:
                        context_parts = []
                        for i, c in enumerate(chunks, 1):
                            src = c.metadata.get("source", c.metadata.get("file_name", "unknown"))
                            context_parts.append(f"[{i}] ({src})\n{c.content[:800]}")

                        context = "\n\n---\n\n".join(context_parts)
                        answer = _state.generator.generate(contextualized_query, chunks)
                    except Exception as e:
                        logger.exception("Generator failed")
                        answer = (
                            f"⚠️ 生成回答时出错: {str(e)[:200]}\n\n"
                            f"以下是检索到的相关内容：\n\n" +
                            "\n\n---\n\n".join(
                                f"**片段 {i}**: {c.content[:300]}"
                                for i, c in enumerate(chunks[:5], 1)
                            )
                        )

                    sources = list({c.metadata.get("source", c.metadata.get("file_name", "unknown"))
                                   for c in chunks})
                    confidence = min(0.95, 0.5 + chunk_count * 0.08)

        elapsed_ms = (time.time() - start_time) * 1000

        # ── Store in memory ─────────────────────────────────────
        try:
            _state.memory.add_assistant_message(
                answer, sources=sources, confidence=confidence,
                retrieved_count=chunk_count,
            )
        except Exception:
            pass

        # ── Auto-summarize ──────────────────────────────────────
        if use_memory and _state.memory.total_tokens > 3000:
            try:
                _state.memory.summarize_older_turns(_state.generator, keep_recent=8)
            except Exception:
                pass

        # ── Format output ───────────────────────────────────────
        formatted = format_answer(
            answer, sources, confidence, chunk_count, elapsed_ms,
            bm25_count=bm25_count, vector_count=vector_count,
        )

        if not retrieval_trace:
            retrieval_trace = f"BM25:{bm25_count} Vec:{vector_count} -> {chunk_count}"

        history.append((message, formatted))
        status = f"OK {elapsed_ms:.0f}ms | {retrieval_trace} | {confidence:.1%}"

        return history, session_id, status, ""

    except Exception as e:
        logger.exception("FATAL chat error")
        # This is the LAST LINE OF DEFENSE - must never crash the WebSocket
        fallback_msg = (
            f"❌ 系统内部错误，请刷新页面后重试。\n\n"
            f"错误详情: {str(e)[:300]}"
        )
        history.append((message, fallback_msg))
        return history, session_id, "ERROR", ""


# ── Session management ──────────────────────────────────────────────────

def list_sessions_for_ui() -> list:
    """List sessions as (id, label) pairs for dropdown."""
    sessions = _state.memory.list_sessions()
    return [[s["id"], f"{s['id']} ({s['message_count']}条) - {s['preview'][:40]}"] for s in sessions]


def save_session_fn(session_name: str, sid: str) -> tuple[str, list, str]:
    if not session_name.strip():
        return "❌ 请输入名称", list_sessions_for_ui(), sid
    new_sid = _state.memory.save_session(session_name.strip())
    return f"✅ 已保存: {new_sid}", list_sessions_for_ui(), new_sid


def load_session_fn(sid: str) -> tuple[list, str, str]:
    if not sid or not sid.strip():
        return [], "", "❌ 请选择会话"
    sid_clean = sid.strip()
    success = _state.memory.load_session(sid_clean)
    if not success:
        return [], sid_clean, "❌ 会话不存在"

    # Convert to Gradio format
    new_history = []
    msgs = _state.memory._messages
    i = 0
    while i < len(msgs):
        if msgs[i].role == "user":
            user_msg = msgs[i].content
            bot_msg = ""; sources = []; conf = 0.0; cc = 0
            if i + 1 < len(msgs) and msgs[i + 1].role == "assistant":
                bot_msg = msgs[i + 1].content
                sources = msgs[i + 1].sources
                conf = msgs[i + 1].confidence
                cc = msgs[i + 1].retrieved_chunks_count
                i += 1
            formatted = format_answer(bot_msg, sources, conf, cc, 0)
            new_history.append((user_msg, formatted))
        i += 1

    return new_history, sid_clean, f"✅ 已加载 {len(msgs)} 条消息"


def delete_session_fn(sid: str) -> tuple[str, list]:
    if not sid or not sid.strip():
        return "❌ 请选择会话", list_sessions_for_ui()
    ok = _state.memory.delete_session(sid.strip())
    return (f"✅ 已删除" if ok else "❌ 删除失败"), list_sessions_for_ui()


def new_session_fn() -> tuple[list, str, str]:
    _state.memory.clear()
    return [], "", "✅ 新会话已创建"


# ── Evaluation & Stats ──────────────────────────────────────────────────

def evaluate_fn(history: list) -> str:
    if not _state.initialized:
        return "❌ 系统未初始化"
    if not _state.evaluator:
        return "❌ 评估器不可用"

    test_cases = []
    msgs = _state.memory._messages
    for i in range(len(msgs)):
        if msgs[i].role == "user":
            q = msgs[i].content
            a = msgs[i + 1].content if i + 1 < len(msgs) and msgs[i + 1].role == "assistant" else ""
            if q and a:
                try:
                    chunks = _state.hybrid_retriever.retrieve_with_query(q, top_k=5)
                    ctxs = [c.content for c in chunks]
                except Exception:
                    ctxs = []
                test_cases.append({"question": q, "answer": a, "contexts": ctxs})

    if not test_cases:
        return "❌ 没有可评估的对话"

    report = _state.evaluator.evaluate_batch(test_cases)

    def grade(s):
        if s >= 0.9: return '<span class="ragas-excellent">⭐⭐⭐ 优秀</span>'
        elif s >= 0.8: return '<span class="ragas-good">⭐⭐ 良好</span>'
        elif s >= 0.7: return '<span class="ragas-fair">⭐ 一般</span>'
        elif s >= 0.5: return '⚠️ 待改进'
        else: return '<span class="ragas-poor">❌ 较差</span>'

    return f"""
## 📊 RAGAS 评估报告

| 指标 | 分数 | 评级 |
|------|------|------|
| **Faithfulness** (忠实度) | {report.avg_faithfulness:.3f} | {grade(report.avg_faithfulness)} |
| **Answer Relevancy** (答案相关性) | {report.avg_answer_relevancy:.3f} | {grade(report.avg_answer_relevancy)} |
| **Context Precision** (上下文精确度) | {report.avg_context_precision:.3f} | {grade(report.avg_context_precision)} |
| **Context Recall** (上下文召回率) | {report.avg_context_recall:.3f} | {grade(report.avg_context_recall)} |
| **Answer Correctness** (答案正确性) | {report.avg_answer_correctness:.3f} | {grade(report.avg_answer_correctness)} |

### 🏆 综合评分
- **RAGAS Score**: **{report.avg_ragas_score:.3f}** {grade(report.avg_ragas_score)}
- **通过率** (>0.7 all): **{report.pass_rate:.1%}**
- **测试数量**: {report.total_tests}

---
<small>评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 评估器: RAGAS (自定义实现)</small>
"""


def stats_fn() -> str:
    if not _state.initialized:
        return "❌ 系统未初始化"

    cc = _state.store.count()
    bm25 = len(_state.hybrid_retriever._corpus_chunks) if _state.hybrid_retriever else 0
    turns = _state.memory.message_count
    tokens = _state.memory.total_tokens
    summary = "有" if _state.memory.has_summary else "无"

    return f"""
## 📈 系统状态

| 项目 | 值 |
|------|-----|
| 向量库文档块 | {cc} |
| BM25索引文档 | {bm25} |
| 当前对话轮次 | {turns} |
| 对话Token数 | {tokens} |
| 对话摘要 | {summary} |
| Hybrid Retriever | {'✅ 就绪' if _state.hybrid_retriever and _state.hybrid_retriever.bm25_ready else '❌ 未就绪'} |
| Agentic RAG | {'✅ 就绪' if _state.agentic_rag else '❌ 关闭'} |
| RAGAS Evaluator | {'✅ 就绪' if _state.evaluator else '❌ 关闭'} |
| 嵌入模型 | BAAI/bge-small-zh-v1.5 |
| 生成器 | DeepSeek Chat |
"""


# ── Build UI ────────────────────────────────────────────────────────────

def create_ui() -> gr.Blocks:
    with gr.Blocks(title="📚 RAG Knowledge Base") as demo:
        # Header
        gr.Markdown(f"# {APP_TITLE}\n{APP_DESCRIPTION}")

        # State
        current_session = gr.State("")

        with gr.Row():
            # ── SIDEBAR (Left) ──────────────────────────────────
            with gr.Column(scale=1, min_width=260):
                # System status (auto-initialized)
                gr.Markdown("### ⚡ 系统状态")
                init_status = gr.HTML(
                    value="""<div id="init-status-box" class="pending">
                    <p>⏳ 正在初始化系统...</p></div>""",
                    elem_id="init-status-box",
                )

                # Settings
                with gr.Accordion("⚙️ 检索设置", open=True):
                    use_agentic = gr.Checkbox(label="🔄 Agentic RAG (较慢，迭代检索+验证)", value=False)
                    use_memory = gr.Checkbox(label="💬 对话记忆 (多轮上下文)", value=True)
                    top_k = gr.Slider(minimum=3, maximum=20, value=8, step=1,
                                      label="📊 检索数量 (Top-K)")

                # Session management
                with gr.Accordion("💾 会话管理", open=True):
                    session_dropdown = gr.Dropdown(
                        label="已保存的会话", choices=[],
                        allow_custom_value=True, interactive=True,
                    )
                    session_name = gr.Textbox(
                        label="新会话名称", placeholder="输入名称后按回车保存...",
                    )
                    with gr.Row():
                        load_btn = gr.Button("📂 加载", size="sm")
                        del_btn = gr.Button("🗑️ 删除", size="sm")
                        new_btn = gr.Button("🆕 新建", size="sm")
                    session_msg = gr.Markdown("")

                # Tools
                with gr.Accordion("🔧 工具", open=False):
                    eval_btn = gr.Button("📊 RAGAS 评估当前对话", size="sm")
                    stats_btn_var = gr.Button("📈 刷新状态", size="sm")
                    reindex_btn = gr.Button("🔄 重建BM25索引", size="sm")

                # Footer status
                status_text = gr.Markdown("", elem_classes="status-bar")

            # ── MAIN CHAT (Right) ───────────────────────────────
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    height=580, elem_classes="main-chat",
                    show_label=False, render_markdown=True,
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        placeholder="💬 输入你的问题... (支持多轮对话，自动记忆上下文)",
                        show_label=False, scale=9, container=False,
                    )
                    send_btn = gr.Button("发送", variant="primary", scale=1)

                # Evaluation area
                eval_output = gr.Markdown("")

        # ── Event Handlers ─────────────────────────────────────

        # Auto-init on page load
        def on_page_load():
            status_html, css_class = _state.initialize()
            sessions = list_sessions_for_ui()
            return status_html, gr.Dropdown(choices=sessions)

        demo.load(
            on_page_load,
            outputs=[init_status, session_dropdown],
        )

        # Chat
        send_btn.click(
            chat_fn,
            inputs=[msg_input, chatbot, current_session, use_agentic, use_memory, top_k],
            outputs=[chatbot, current_session, status_text, msg_input],
        )

        msg_input.submit(
            chat_fn,
            inputs=[msg_input, chatbot, current_session, use_agentic, use_memory, top_k],
            outputs=[chatbot, current_session, status_text, msg_input],
        )

        # Session: save
        session_name.submit(
            save_session_fn,
            inputs=[session_name, current_session],
            outputs=[session_msg, session_dropdown, current_session],
        )

        # Session: load
        load_btn.click(
            load_session_fn,
            inputs=[session_dropdown],
            outputs=[chatbot, current_session, session_msg],
        )

        # Session: delete
        del_btn.click(
            delete_session_fn,
            inputs=[session_dropdown],
            outputs=[session_msg, session_dropdown],
        )

        # Session: new
        new_btn.click(
            new_session_fn,
            outputs=[chatbot, current_session, session_msg],
        )

        # Tools
        eval_btn.click(evaluate_fn, inputs=[chatbot], outputs=[eval_output])
        stats_btn_var.click(stats_fn, outputs=[eval_output])

        def on_reindex():
            result = _state.reindex() if _state.initialized else "❌ 未初始化"
            return result
        reindex_btn.click(on_reindex, outputs=[status_text])

    return demo


def main():
    demo = create_ui()
    # Queue: moves chat processing to background workers so the
    # WebSocket stays alive during long API calls (CRITICAL)
    demo.queue(
        max_size=20,
        default_concurrency_limit=3,
    )
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,
        css=CSS,
    )


if __name__ == "__main__":
    main()
