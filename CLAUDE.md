# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# One-click launch (Windows — double-click 启动.bat or run):
python launch.py

# Start web server directly:
python -m src.web.flask_server          # Flask REST API (primary, reliable)
python -m src.web.app                   # Old Gradio UI (deprecated, WebSocket issues)

# CLI:
python -m src.cli.main ingest [path]    # Ingest documents into knowledge base
python -m src.cli.main query "问题"     # Single Q&A
python -m src.cli.main interactive      # Interactive chat (Rich TUI)
python -m src.cli.main stats            # KB statistics
python -m src.cli.main list             # List registered plugins
python -m src.cli.main clear            # Clear the vector store
```

## Architecture

### Plugin Registry

Every component type (loader, chunker, embedder, store, retriever, generator, middleware) uses a class-level registry in `src/core/registry.py`. Plugins self-register via decorator:

```python
@Registry.register_retriever("hybrid")
class HybridRetriever(BaseRetriever): ...
```

Plugins are discovered by importing their modules. The CLI and web server both bootstrap by importing all plugin modules at startup. Lookup is by name string: `Registry.get_retriever("hybrid")` returns the class, not an instance.

### Configuration

`config.yaml` is merged over hardcoded defaults in `src/core/config.py`. Access is via dotted keys: `cfg.get("pipeline.query.top_k")`. The `get_component_config("embeddings", "bge")` method returns the sub-dict for a named component. The `.env` file is loaded separately (API keys, `HF_ENDPOINT` mirror) — not through the Config class.

### Pipeline

`src/core/pipeline.py` orchestrates two flows:

- **Ingest**: Loader → [Middleware] → Chunker → Embedder → Store
- **Query**: [Middleware] → Embedder → Retriever → Generator → [Middleware]

Components are instantiated by name via the Registry. Middleware hooks run before/after stages (PII anonymization, text cleaning).

### Data Flow

`Document` (raw file) → `Chunk` (with embedding vector) → stored in ChromaDB. Chunks carry metadata including `source` (file path), `document_id`, `chunk_index`. The `Chunk.embedding` field holds the dense vector.

### Retrieval Strategies

- **Simple** (`src/retrievers/simple_retriever.py`): pure vector similarity via ChromaDB
- **Hybrid** (`src/retrievers/hybrid_retriever.py`): BM25 (keyword via `rank-bm25` + `jieba` for Chinese tokenization) + vector search, fused with Reciprocal Rank Fusion (RRF). Default weights: 0.3 BM25, 0.7 vector. Tokenizer uses jieba word segmentation + character bigrams for Chinese; whitespace splitting for English.

The hybrid retriever maintains its own BM25 index in memory (`_corpus_chunks`, `_corpus_tokens`). Call `rebuild_from_store()` to sync it from ChromaDB after ingest.

### Embedder

`src/embeddings/bge_embedder.py` uses `BAAI/bge-small-zh-v1.5` (512-dim) via sentence-transformers. Three-tier loading: direct download → HF mirror (`hf-mirror.com` for China) → offline fallback (MD5-hashed character n-gram embedding). Model is a class-level singleton — first load takes ~25-40s due to HF mirror verification; subsequent instances reuse the cached model.

### Generator

`src/generators/deepseek_generator.py` wraps DeepSeek's OpenAI-compatible API. Key behaviors:
- API key loaded from `DEEPSEEK_API_KEY` env var or `.env` file (scanned from cwd and project root)
- Client created lazily, `timeout=30.0`, `max_retries=0` (retry logic in `_call_api` with 2 attempts)
- `generate_raw(prompt)` for single-prompt calls (agents, scoring)
- `generate_with_messages(messages)` for pre-built message lists
- Falls back to showing retrieved chunks if API fails — never throws

### Agentic RAG

`src/core/agentic_rag.py`: Plan → Retrieve → Synthesize loop. Default `fast_mode=True` uses 2 API calls (plan + synthesize). Full mode adds reflect, followup queries, and rerank stages. Returns `AgenticResult` with answer, confidence score, sub-queries, and sources.

### Conversation Memory

`src/core/conversation.py`: `ConversationMemory` manages multi-turn state with:
- Query rewriting (resolves pronouns, demonstratives via LLM call)
- Sliding context window with token estimation
- Auto-summarization of older turns when tokens exceed threshold
- Session persistence to `data/sessions/` (JSON files)
- Follow-up detection (short queries in conversation context)

### Web Layer

Two servers exist:
- **`src/web/flask_server.py`** (primary): Flask REST API at `localhost:7860`. Synchronous init before `app.run()` — server starts listening only after model loads. Frontend in `src/web/static/` (vanilla HTML/CSS/JS). API routes: `/api/status`, `/api/chat`, `/api/test` (self-test), `/api/sessions/*`. No WebSocket — pure HTTP, no connection issues.
- **`src/web/app.py`** (deprecated): Gradio UI. Removed as primary due to WebSocket disconnection problems. May still be imported by old code.

### RAGAS Evaluation

`src/core/ragas_eval.py`: 5-metric evaluation (faithfulness, answer relevancy, context precision, context recall, answer correctness). Dual-mode: LLM-based and heuristic. Critical detail for Chinese text: uses sliding-window n-grams (2-4 chars) for overlap, NOT a greedy `{3,}` regex which matches entire sentences.

### Self-Test System

`/api/test` endpoint in flask_server.py generates questions from KB content, runs the RAG pipeline on each, and scores answers on 4 dimensions (grounding, relevance, completeness, clarity + overall LLM judge). Target: 90/100 average. Scoring uses a single combined LLM call for efficiency.

### China-Specific Setup

- `HF_ENDPOINT=https://hf-mirror.com` in `.env` — required for HuggingFace model downloads
- DeepSeek API at `api.deepseek.com`
- Project uses `jieba` for Chinese tokenization in BM25

### Key Dependencies

`chromadb` (vector store), `sentence-transformers` (embeddings), `openai` (DeepSeek client), `rank-bm25` (BM25), `jieba` (Chinese tokenizer), `flask` + `flask-cors` (web server), `pyyaml` (config), `rich` (CLI).
