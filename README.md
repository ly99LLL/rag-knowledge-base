# RAG Knowledge Base

Personal knowledge base RAG system — turn your notes and journal entries into a conversational knowledge assistant. Designed for Chinese text with hybrid BM25+vector retrieval, multi-turn dialogue memory, built-in quality evaluation, and one-click launch.

## Architecture

```
Query:  Browser (HTML/JS) ──HTTP──► Flask REST API
                                        │
                                   ┌────▼────────────────────────────┐
                                   │  Conversation Memory             │
                                   │  (query rewrite, sliding window) │
                                   └────┬────────────────────────────┘
                                        │
                                   ┌────▼──────────┐
                                   │ Hybrid Retriever│
                                   │ BM25 + Vector   │──► ChromaDB (285 chunks)
                                   │ RRF fusion      │──► BM25 index (in-memory)
                                   └────┬──────────┘
                                        │
                                   ┌────▼──────────────┐
                                   │ DeepSeek Generator │
                                   │ (OpenAI-compatible)│
                                   └────┬──────────────┘
                                        │
                                   Answer + Sources

Ingest:  Documents ──► Loader ──► [Middleware] ──► Chunker ──► BGE Embedder ──► ChromaDB
```

## Features

| Feature | Description |
|---------|-------------|
| **Hybrid Retrieval** | BM25 keyword matching + BGE vector semantic search, fused with Reciprocal Rank Fusion (default: 0.3 BM25, 0.7 vector) |
| **Agentic RAG** | Multi-step Plan -> Retrieve -> Synthesize loop with confidence scoring. Fast mode: 2 API calls. Full mode adds reflection, follow-up queries, and reranking |
| **Multi-turn Conversation** | Context memory with query rewriting (pronoun/ellipsis resolution), sliding window, and auto-summarization of older turns |
| **RAGAS Evaluation** | 5 built-in metrics: Faithfulness, Answer Relevancy, Context Precision, Context Recall, Answer Correctness. LLM + heuristic dual mode |
| **Self-Test System** | Auto-generates questions from knowledge base, runs full RAG pipeline on each, scores answers via LLM judge. Targets >= 90/100 average |
| **Session Management** | Save, load, and delete conversation sessions. File-backed persistence in `data/sessions/` |
| **PII Protection** | 4-layer Chinese name detection and anonymization middleware |
| **Plugin Architecture** | Loader, Chunker, Embedder, Store, Retriever, Generator, and Middleware are all pluggable via decorator-based registry |

## Quick Start

### Prerequisites

- Python 3.9+
- DeepSeek API key ([platform.deepseek.com](https://platform.deepseek.com))

### Setup

```bash
# 1. Clone
git clone https://github.com/ly99LLL/rag-knowledge-base.git
cd rag-knowledge-base

# 2. Configure API key
echo "DEEPSEEK_API_KEY=your-key-here" > .env
echo "HF_ENDPOINT=https://hf-mirror.com" >> .env   # Required in China

# 3. Launch (auto-installs dependencies)
python launch.py
# Or on Windows: double-click 启动.bat
```

First launch takes 25-40 seconds while the BGE embedding model downloads/verifies. Subsequent launches take ~3 seconds. Browser opens automatically to `http://localhost:7860`.

### Add Your Documents

Place `.txt`, `.md`, or `.pdf` files in `data/documents/`, then ingest:

```bash
python -m src.cli.main ingest
```

## Configuration

Edit `config.yaml` to customize the pipeline. Key sections:

```yaml
pipeline:
  query:
    retriever: "hybrid"      # "simple" (vector-only) or "hybrid" (BM25+vector)
    generator: "deepseek"
    top_k: 5

agentic:
  enabled: true
  max_iterations: 3
  final_top_k: 15

retrievers:
  # Hybrid retriever RRF settings
  rrf_k: 60                  # Higher = more weight on rank position
  bm25_weight: 0.3           # 0 = all vector, 1 = all BM25
  vector_weight: 0.7

generators:
  deepseek:
    model: "deepseek-chat"
    max_tokens: 2000
    temperature: 0.7
```

Configuration merges over built-in defaults in `src/core/config.py`. Missing keys fall back silently — the file itself is optional.

### Environment Variables (`.env`)

| Variable | Required | Purpose |
|----------|----------|---------|
| `DEEPSEEK_API_KEY` | Yes | DeepSeek API key |
| `HF_ENDPOINT` | China only | HuggingFace mirror (`https://hf-mirror.com`) |

## CLI Commands

```bash
python -m src.cli.main ingest [path]     # Import documents into the knowledge base
python -m src.cli.main query "question"   # Single question-answer
python -m src.cli.main interactive        # Interactive chat (Rich TUI, Markdown rendering)
python -m src.cli.main stats              # Show chunk count, embedder, generator
python -m src.cli.main list               # List all registered plugins
python -m src.cli.main clear              # Delete all chunks from the vector store
```

## Web Interface

### UI Overview

The web interface has three panels:

- **Left sidebar**: System status (chunk count, BM25 index state, generator health), retrieval settings (top-K slider, memory toggle), session management (save/load/delete), and tools (self-test, refresh)
- **Center**: Chat area showing Q&A with source citations, retrieval method breakdown (BM25 vs vector counts), confidence scores, and response time
- **Bottom**: Text input with auto-resize, send button, and status bar

The frontend auto-polls the server during startup and shows "Model loading, please wait..." while the embedder initializes. No WebSocket — pure HTTP request/response.

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/status` | System status (chunk count, BM25 state, generator readiness) |
| `POST` | `/api/chat` | Send message, get answer with sources and metadata |
| `GET` | `/api/sessions` | List saved conversation sessions |
| `POST` | `/api/sessions` | Save current session with name |
| `POST` | `/api/sessions/<id>/load` | Load a saved session |
| `DELETE` | `/api/sessions/<id>` | Delete a session |
| `POST` | `/api/sessions/new` | Create empty session |
| `POST` | `/api/test` | Run self-test (generates questions, evaluates answers) |

Chat request body:
```json
{
  "message": "作者最近在忙什么？",
  "session_id": "",
  "use_agentic": false,
  "use_memory": true,
  "top_k": 8
}
```

Chat response includes `answer`, `sources`, `confidence`, `chunk_count`, `bm25_count`, `vector_count`, `elapsed_ms`, and `source_details`.

## Retrieval Pipeline

### Hybrid Search Details

The hybrid retriever combines two independent ranking systems:

1. **BM25 (keyword)**: Uses `jieba` for Chinese word segmentation + character bigrams. For non-Chinese text, falls back to whitespace-split alphanumeric tokens. Tokens are deduplicated while preserving order.

2. **Vector (semantic)**: BGE-small-zh-v1.5 embeddings (512-dim) searched via ChromaDB with cosine similarity.

3. **RRF Fusion**: `score = weight / (k + rank)` where `k = 60`. BM25 weight 0.3, vector weight 0.7.

### BGE Embedder Strategy

Three-tier loading, attempted in order:
1. Direct download from HuggingFace
2. Download via `hf-mirror.com` (China mirror)
3. Offline fallback: MD5-hashed character n-gram embedding (512-dim). Lower accuracy but works completely offline

The model is a class-level singleton — loaded once, reused across all instances.

### DeepSeek Generator

OpenAI-compatible client with:
- Lazy initialization (client created on first use)
- 30-second per-call timeout
- 2 retry attempts with 1.5s backoff
- Falls back to displaying retrieved chunks if API fails — never throws
- Two generation modes: `generate(prompt, chunks)` for full RAG context, `generate_raw(prompt)` for agent/score calls

## Evaluation System

### RAGAS Metrics

| Metric | What It Measures | Method |
|--------|-----------------|--------|
| Faithfulness | Is the answer grounded in retrieved context? | LLM judge |
| Answer Relevancy | Does the answer address the question? | LLM judge |
| Context Precision | Are retrieved chunks relevant? | LLM judge |
| Context Recall | Did we retrieve all needed info? | LLM judge |
| Answer Correctness | Is the answer factually correct? | LLM judge (with ground truth) |

### Self-Test

The self-test system (`/api/test` endpoint):
1. Samples diverse chunks from the knowledge base
2. Generates questions from those chunks via LLM
3. Runs each question through the full RAG pipeline
4. Scores answers on grounding, relevance, completeness, clarity, and overall quality
5. Reports average score — target is 90/100

## Project Structure

```
rag-kb/
├── launch.py                 # One-click launcher (auto-installs deps)
├── 启动.bat                  # Windows double-click entry point
├── config.yaml               # User configuration (overrides built-in defaults)
├── requirements.txt          # Python dependencies
├── .env                      # API keys (gitignored, required)
├── CLAUDE.md                 # Guidance for AI coding assistants
│
├── src/
│   ├── core/                 # Engine: config, pipeline, registry, document models
│   │   ├── pipeline.py       # Orchestrates ingest and query flows
│   │   ├── agentic_rag.py    # Multi-step iterative RAG
│   │   ├── conversation.py   # Multi-turn dialogue memory
│   │   └── ragas_eval.py     # 5-metric quality evaluation
│   │
│   ├── loaders/              # Document loaders (text, directory, PDF)
│   ├── chunkers/             # Text splitters (recursive, markdown)
│   ├── embeddings/           # BGE embedder with offline fallback
│   ├── stores/               # ChromaDB vector store
│   ├── retrievers/           # Simple (vector) and Hybrid (BM25+vector)
│   ├── generators/           # DeepSeek generator (OpenAI-compatible)
│   ├── middleware/            # PII anonymizer, text cleaner
│   ├── cli/                  # Command-line interface
│   └── web/                  # Flask server + vanilla HTML/CSS/JS frontend
│
└── data/
    ├── documents/            # Your notes (committed — this is the knowledge base)
    ├── vectors/              # ChromaDB persistence (auto-generated, gitignored)
    └── sessions/             # Conversation history (auto-generated, gitignored)
```

## Adding New Components

Create a class inheriting from the appropriate base class and register it with a decorator:

```python
from src.retrievers.base import BaseRetriever
from src.core.registry import Registry

@Registry.register_retriever("my_retriever")
class MyRetriever(BaseRetriever):
    def retrieve(self, query_vector, top_k=5, query_text=""):
        # Your retrieval logic
        return chunks
```

Then reference it in `config.yaml`:

```yaml
pipeline:
  query:
    retriever: "my_retriever"
```

The module must be imported somewhere for the decorator to execute — add the import to `src/cli/main.py` and/or `src/web/flask_server.py`.

## Notes

- **First launch is slow**: The BGE model validates its cache against HuggingFace on every cold start (~20 HEAD requests). This is normal sentence-transformers behavior. Cached launches are fast.
- **BM25 index is in-memory**: Rebuild it via `hybrid_retriever.rebuild_from_store()` after ingesting new documents. The web server does this automatically during init.
- **Chinese text**: The tokenizer uses jieba for word segmentation plus character bigrams/trigrams for fuzzy matching. This handles Chinese text without spaces between words.
- **API key security**: The `.env` file is gitignored. Never commit it. The generator scans both the current working directory and the project root for `.env`.
