# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# One-click launch (Windows — double-click 启动.bat or run):
python launch.py                         # Auto-installs deps, loads .env, starts Flask, opens browser

# Start web server directly:
python -m src.web.flask_server           # Flask REST API at localhost:7860 (primary)

# CLI:
python -m src.cli.main ingest [path]     # Ingest documents into knowledge base
python -m src.cli.main query "问题"      # Single Q&A
python -m src.cli.main interactive       # Interactive chat (Rich TUI)
python -m src.cli.main stats             # KB statistics
python -m src.cli.main list              # List registered plugins
python -m src.cli.main clear             # Clear the vector store
```

`launch.py` installs missing deps automatically via pip before starting the server. It loads `.env` into the environment. The Flask server initializes synchronously (model + BM25 index) before `app.run()` — first start takes ~25-40s due to HF mirror verification; subsequent starts reuse cached model files (~3s).

## Architecture

### Plugin Registry (`src/core/registry.py`)

Every component type (loader, chunker, embedder, store, retriever, generator, middleware) uses a class-level registry. Plugins self-register via decorator:

```python
@Registry.register_retriever("hybrid")
class HybridRetriever(BaseRetriever): ...
```

Plugins are discovered by importing their modules. The CLI (`src/cli/main.py`) and web server (`src/web/flask_server.py`) both bootstrap by importing all plugin modules at startup via explicit `import` statements with `# noqa: F401` — these trigger the decorators. Lookup is by name string: `Registry.get_retriever("hybrid")` returns the class, not an instance.

If a plugin module is NOT imported before use, the registry raises `KeyError` with available options and a hint: "did you import the plugin module?".

### Configuration (`src/core/config.py`)

`config.yaml` is deep-merged over hardcoded defaults in `_DEFAULTS` via `_deep_merge()`. Access is via dotted keys: `cfg.get("pipeline.query.top_k")`. The `get_component_config("embeddings", "bge")` method returns the sub-dict for a named component. The `.env` file is loaded separately (API keys, `HF_ENDPOINT` mirror) — not through the Config class. `Config.defaults()` returns pure built-in defaults with no file.

**Critical default difference**: `_DEFAULTS` has `retriever: "simple"`, but `config.yaml` overrides it to `"hybrid"`. If `config.yaml` is missing, the system silently falls back to simple vector-only retrieval — BM25 won't be available.

### Pipeline (`src/core/pipeline.py`)

Orchestrates two flows:

- **Ingest**: Loader → [Middleware.after_load] → Chunker → [Middleware.after_chunk] → Embedder → Store
- **Query**: [Middleware.before_query] → Embedder → Retriever → Generator → [Middleware.after_generate]

Components are instantiated by name via the Registry using `_make_*` factory methods. Middleware hooks are called before/after stages. The `retrieve_only()` method retrieves chunks without generating an answer.

### Data Flow

`Document` (raw file, with `source_path` and `metadata`) → `Chunk` (with `content`, `embedding` vector, `document_id`, `chunk_index`, `metadata`). Both are dataclasses with UUID `id` fields. `Chunk.embedding` holds the dense vector (list of floats).

**Data directories:**
- `data/documents/` — 42 Chinese journal entries (.txt) + notes.md (committed)
- `data/vectors/` — ChromaDB persistence, auto-generated, gitignored
- `data/sessions/` — Conversation history JSON files, gitignored
- `.env` — API key + `HF_ENDPOINT` mirror setting, gitignored, required for operation

### Retrieval Strategies

- **Simple** (`src/retrievers/simple_retriever.py`): Pure vector similarity via ChromaDB's built-in `collection.query()`. Fast but misses exact keyword matches.
- **Hybrid** (`src/retrievers/hybrid_retriever.py`): BM25 (keyword via `rank-bm25` + `jieba`) + vector search, fused with Reciprocal Rank Fusion (RRF, k=60). Default weights: BM25 0.3, vector 0.7. `candidate_pool=50` controls how many results each retriever contributes before fusion. The tokenizer uses: (1) jieba word segmentation when available AND text > 3 chars, (2) character bigrams for fuzzy matching, (3) character trigrams for precision, (4) whitespace splitting for English/numbers. Deduplicates tokens while preserving order.

`retrieve_with_trace()` returns separate `(bm25_chunks, vector_chunks)` for UI display. The BM25 index (`_corpus_chunks`, `_corpus_tokens`, `_bm25`) is in-memory — must call `rebuild_from_store()` after any ingest. The web server does this during init; the CLI does NOT do it automatically.

### Embedder (`src/embeddings/bge_embedder.py`)

Uses `BAAI/bge-small-zh-v1.5` (512-dim) via sentence-transformers with L2 normalization. **Singleton pattern**: model is stored at class level (`BGEEmbedder._model`), shared across all instances. **Three-tier loading strategy**:

1. Direct download (uses `HF_ENDPOINT` env var if set)
2. HF mirror (`hf-mirror.com` for China) — temporarily overrides `HF_ENDPOINT`
3. Offline fallback: MD5-hashed character n-gram embedding (512-dim, L2 normalized). Splits text into CJK bigrams + English words, hashes each to a dimension via MD5, builds a sparse vector. Lower accuracy but works completely offline.

First load takes ~25-40s due to sentence-transformers making ~20 HEAD requests to verify cached model files against the HF repo. Subsequent instances reuse the cached singleton.

### Generator (`src/generators/deepseek_generator.py`)

Wraps DeepSeek's OpenAI-compatible API. Key behaviors:
- API key loaded from `DEEPSEEK_API_KEY` env var or `.env` file (scanned from `cwd` and project root, two directories up from the module)
- Client created lazily on first access (`self.client` property), `timeout=30.0`, `max_retries=0` (retry logic is manual in `_call_api` with 2 attempts, 1.5s delay between)
- `generate_raw(prompt)` — single prompt for agents/rewriting/evaluation (max_tokens=600, temperature=0.3)
- `generate_with_messages(messages)` — pre-built message lists for synthesizer
- `generate(query, chunks)` — builds context from chunks (capped at 800 chars each), constructs system+user messages, calls API
- Falls back to showing retrieved chunks if API fails: `"[API 调用失败...]\n\n以下是检索到的相关内容：\n\n..."` — never throws
- `is_ready()` and `get_error()` for frontend status polling

### Agentic RAG (`src/core/agentic_rag.py`)

Plan → Retrieve → Synthesize loop. Returns `AgenticResult` dataclass with answer, confidence score, sub-queries, sources, iteration count, verification status.

**Fast mode** (default, 2 API calls):
1. `_plan()` — decompose question into 2-4 sub-queries (1 API call)
2. Multi-angle retrieval (0 API calls, pure vector search, `top_k_per_query=8`)
3. `_synthesize()` — generate final answer from all unique chunks (1 API call)

**Full mode** (5-6 API calls): adds `_llm_reflect()` (enough info? YES/NO), `_generate_followup_queries()` (1-2 new angles), `_rerank()` (LLM scores 0-10 per chunk).

Confidence is heuristic: `min(0.92, 0.4 + chunk_count * 0.07 + source_count * 0.04)`. Fallback: `_fallback_synthesize()` returns chunks as-is if LLM fails.

### Conversation Memory (`src/core/conversation.py`)

`ConversationMemory` manages multi-turn state with:
- **Query rewriting**: `build_contextualized_query()` — detects follow-ups via 8 regex patterns (pronouns: `他/她/它`, demonstratives: `这个/那个`, continuations: `还有/另外`, clarifications: `什么意思/为什么`, etc.) + short-query heuristic (< 5 chars with prior context). Rewrites via LLM (preferred) or heuristic (prepend last topic keywords).
- **Sliding context window**: `get_context_for_llm()` — system messages first → summary (max 30% of budget) → recent messages (newest-first count, then reverse, max 85% of budget) → current query always included.
- **Auto-summarization**: `summarize_older_turns()` — when tokens exceed threshold (3000), older turns compressed to a `ConversationSummary` with topics, entities, key conclusions. `_maybe_compress()` triggers a log warning at threshold.
- **Token estimation**: `estimate_tokens()` — Chinese ~0.6 tokens/char, English ~0.25 tokens/char. Approximate but sufficient for context window management.
- **Session persistence**: `save_session()` / `load_session()` / `list_sessions()` / `delete_session()` — JSON files in `data/sessions/`. Session ID is MD5 hash of timestamp+message count.

### Middleware System

Middleware runs in order (from `config.yaml` `middleware:` list). Hook methods:
- `after_load(documents)` — called after loader, receives/modifies Document list
- `after_chunk(chunks)` — called after chunker, receives/modifies Chunk list
- `before_query(query)` — called before embedding, receives/modifies query string
- `after_generate(answer)` — called after generation, receives/modifies answer string

**PII Anonymizer** (`src/middleware/pii_anonymizer.py`): Base implementation. Detects Chinese names via two regex patterns: `surname + 1-2 given chars` and `surname + reduplicated given char (\1)`. Uses 99 common surnames. Names replaced with deterministic fake names via MD5 hash → index into fake name pool. Config: `reverse_in_output` controls whether fake names are restored in answers.

**Smart Anonymizer** (`src/middleware/smart_anonymizer.py`): Advanced 4-layer detection:
- L1: Explicit mapping from config
- L2: Context-anchored — names near social verbs (说/告诉/觉得/通知...), social prepositions (和/跟/找/认识...), role titles (老师/同学/朋友/舍友...). Weight: 3x
- L3: Frequency analysis — names appearing across multiple files
- L4: Surname regex (183 surnames) + 60+ stop words + 40+ stop 2-char words. Weight: 1x

Uses `Counter` for candidates, requires context-match OR ≥3 appearances. Includes `scan_and_build_map()` for directory-wide analysis.

**Text Cleaner** (`src/middleware/text_cleaner.py`): Removes zero-width characters, control characters, normalizes whitespace and line breaks.

### RAGAS Evaluation (`src/core/ragas_eval.py`)

5-metric evaluation framework (no LangChain dependency):

| Metric | Weight | Method |
|--------|--------|--------|
| Faithfulness | 30% | Extract claims → check each against context (LLM or n-gram overlap) |
| Answer Relevancy | 20% | Generate questions from answer → measure similarity to original |
| Context Precision | 20% | Per-chunk relevance judgment with position weighting (1/(rank+1)) |
| Context Recall | 20% | Extract info points from ground truth → check coverage in contexts |
| Answer Correctness | 10% | LLM 0-10 score or lexical overlap with ground truth |

**Critical Chinese detail**: The heuristic claim verification uses sliding-window n-grams (2, 3, 4 characters) for overlap — NOT a greedy `{3,}` regex which would match entire sentences and produce false positives. `coverage > 0.3` threshold for support. Results in `RAGASResult` dataclass, aggregate in `RAGASReport` with mean, std, pass rate.

### Web Layer (`src/web/flask_server.py`)

Flask REST API at `localhost:7860`. **Synchronous init**: `SystemState.initialize()` runs before `app.run()` — server starts listening only after model loads + BM25 index rebuilds. This avoids race conditions on first request. Frontend polls `/api/status` with 2-second intervals, up to 90 seconds (45 attempts), showing loading state.

`SystemState` is a module-level singleton (`_state`) holding config, embedder, store, generator, hybrid_retriever, memory, evaluator, agentic_rag. The `.env` file is loaded from both `cwd` and project root (2 directories up from flask_server.py).

**Self-test** (`/api/test`): Generates questions from random KB samples → runs hybrid retrieval → generates answers → scores each on 4 dimensions (grounding, relevance, completeness, clarity) + overall LLM judge → weighted total. Target: ≥90/100 average. Uses a single combined LLM call for efficiency. Question generation uses seed=42 for reproducibility.

**Frontend** (`src/web/static/`): Vanilla HTML/CSS/JS, zero framework dependencies. `app.js` handles: status polling (2s intervals, 90s timeout), chat message send/receive, session CRUD, self-test execution and rendering, settings (memory toggle, top-k slider). Messages show BM25/Vector retrieval counts and confidence color-coding (high≥70 green, med≥50 orange, low<50 red).

### CLI (`src/cli/main.py`)

Rich-based terminal interface. 6 commands: `ingest`, `query`, `interactive`, `stats`, `list`, `clear`. `_find_config()` walks up directory tree to find `config.yaml`. Interactive mode supports Rich Markdown rendering with `console.status()` spinner during query. Fallback interactive mode if Rich not installed.

### China-Specific Setup

- `HF_ENDPOINT=https://hf-mirror.com` in `.env` — required for HuggingFace model downloads
- DeepSeek API at `api.deepseek.com` (accessible from China)
- Project uses `jieba` for Chinese tokenization in BM25
- All system prompts and UI text in Chinese

### Key Dependencies

`chromadb` (vector store), `sentence-transformers` (embeddings), `openai` (DeepSeek client), `rank-bm25` (BM25), `jieba` (Chinese tokenizer), `flask` + `flask-cors` (web server), `pyyaml` (config), `rich` + `click` (CLI), `numpy` + `scipy` (scientific). Note: `requirements.txt` lists `gradio>=6.0` for the deprecated `src/web/app.py`; `launch.py` does NOT install gradio — it installs flask and flask-cors instead.

## Gotchas

1. **Config defaults mismatch**: `src/core/config.py` defaults have `retriever: "simple"`, but `config.yaml` overrides it to `"hybrid"`. If `config.yaml` is missing or corrupted, the system silently falls back to simple vector-only retrieval — BM25 won't be available, and answers will be lower quality without any warning.

2. **BM25 index is in-memory only**: Must call `hybrid_retriever.rebuild_from_store()` after any ingest to sync the BM25 index with ChromaDB. The web server does this during `SystemState.initialize()`. The CLI does NOT do it automatically — after `python -m src.cli.main ingest`, you must manually rebuild or restart the CLI.

3. **Model load blocks startup**: The BGE embedder validates cached files against HF mirror on every cold start. This takes ~25-40s even when model files are cached locally because sentence-transformers makes ~20 HEAD requests to verify the repo. This is normal — the frontend polls `/api/status` with a 90-second retry window. Subsequent warm starts reuse the singleton and take ~3s.

4. **Port 7860 conflicts**: Both Flask and old Gradio servers use port 7860. If you see `{"detail":"Not Found"}` (FastAPI format, not Flask format), the old Gradio server is running. Kill it with `taskkill //F //IM python.exe` on Windows.

5. **Chinese text in curl**: Curl from bash garbles Chinese characters in JSON due to encoding issues. Use Python's `urllib.request` or the web UI to test the API with Chinese text.

6. **Embedder singleton**: `BGEEmbedder._model` is a class-level attribute. If the first load fails and falls back to offline mode, ALL subsequent instances will use the fallback. Restart the process to retry with the real model.

7. **Generator never throws**: `_call_api()` always returns a string — either the response or an error message prefixed with `[API ...]`. Check for `[API` prefix to detect failures. The `generate()` method adds a fallback with retrieved chunks when API fails.

8. **RRF k=60 is tuned for this corpus**: The RRF parameter k=60 was chosen for this specific 285-chunk corpus. For significantly larger corpora, you may want to increase k (smoother fusion) or adjust weights.

9. **Token estimation is approximate**: `estimate_tokens()` uses heuristic ratios (0.6 for Chinese, 0.25 for English), NOT tiktoken. It's sufficient for context window management but NOT for strict API limits. The sliding window uses 85% of budget as cutoff to leave room.

10. **Middleware order matters**: In `config.yaml`, middleware is applied in listed order. If PII anonymizer runs AFTER text cleaner, names in cleaned text may be missed. Current order (`pii_anonymizer` → `text_cleaner`) is correct.

11. **Agentic RAG sub-queries go to vector store, not hybrid**: In `agentic_rag.py`, sub-query retrieval uses `self._store.search()` (pure vector) not the hybrid retriever. Hybrid retrieval (BM25 + Vector) is used in the non-agentic path via `flask_server.py`.

12. **Session files are not cleaned automatically**: `data/sessions/` can accumulate old JSON files. There's no automatic cleanup — orphaned session files from deleted conversations persist on disk.

13. **`requirements.txt` has unused `gradio>=6.0`**: The Gradio UI (`src/web/app.py`) is deprecated. `launch.py` does NOT install gradio. If someone does `pip install -r requirements.txt`, gradio will be installed unnecessarily.
