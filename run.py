# -*- coding: utf-8 -*-
"""Optimized 2-Stage RAG Knowledge Base.

Usage:
    run_py311.bat ingest          Anonymize + index documents
    run_py311.bat query "text"    Ask a question
    run_py311.bat interactive     Interactive Q&A
    run_py311.bat evaluate        Run 1000+ param optimization
    run_py311.bat best            Show best params from evaluation
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# Load DeepSeek API key from environment or local .env file
if not os.environ.get("DEEPSEEK_API_KEY"):
    env_file = os.path.join(ROOT, ".env")
    if os.path.exists(env_file):
        for line in open(env_file, encoding="utf-8"):
            line = line.strip()
            if line.startswith("DEEPSEEK_API_KEY="):
                os.environ["DEEPSEEK_API_KEY"] = line.split("=", 1)[1].strip()
                break
if not os.environ.get("DEEPSEEK_API_KEY"):
    print("Warning: DEEPSEEK_API_KEY not set. Create a .env file or set environment variable.")

# Bootstrap: import all plugin modules so they self-register
import src.loaders.text_loader             # noqa: F401
import src.loaders.directory_loader        # noqa: F401
import src.loaders.pdf_loader              # noqa: F401
import src.chunkers.recursive_chunker       # noqa: F401
import src.chunkers.markdown_chunker        # noqa: F401
import src.embeddings.bge_embedder          # noqa: F401
import src.stores.chroma_store              # noqa: F401
import src.retrievers.simple_retriever      # noqa: F401
import src.generators.deepseek_generator    # noqa: F401
import src.middleware.pii_anonymizer        # noqa: F401
import src.middleware.text_cleaner          # noqa: F401


_CFG_PATH = os.path.join(ROOT, "config.yaml")


def _get_components(k: int = 10, rerank: str = "keyword", top_n: int = 3):
    """Instantiate and return the core components."""
    from src.core.config import Config
    from src.embeddings.bge_embedder import BGEEmbedder
    from src.stores.chroma_store import ChromaStore
    from src.generators.deepseek_generator import DeepSeekGenerator

    cfg = Config.from_yaml(_CFG_PATH)

    embedder = BGEEmbedder(cfg.get_component_config("embeddings", "bge"))
    store = ChromaStore(cfg.get_component_config("stores", "chroma"))
    generator = DeepSeekGenerator(cfg.get_component_config("generators", "deepseek"))

    return embedder, store, generator, cfg


# ── Commands ──────────────────────────────────────────────────────────

def cmd_ingest():
    """Anonymize + chunk + embed + store."""
    from src.core.pipeline import Pipeline
    from src.core.config import Config
    from src.middleware.smart_anonymizer import SmartAnonymizer

    # Step 1: Anonymize
    docs_dir = os.path.join(ROOT, "data", "documents")
    anon = SmartAnonymizer({"enabled": True, "auto_detect": True})
    names = anon.scan_and_build_map(docs_dir)
    print(f"Names detected & anonymized: {len(names)}")
    anon.anonymize_directory(docs_dir)

    # Step 2: Ingest
    cfg = Config.from_yaml(_CFG_PATH)
    pipeline = Pipeline(cfg)
    count = pipeline.ingest()
    print(f"Chunks stored in vector DB: {count}")
    print("Ready! Use: run_py311.bat query \"your question\"")


def cmd_query(question: str):
    """Run a query through the optimized 2-stage RAG pipeline."""
    from src.core.optimized_rag import OptimizedRAG

    embedder, store, generator, cfg = _get_components()
    agentic_cfg = cfg.get("agentic", {})

    rag = OptimizedRAG(
        embedder, store, generator,
        k_retrieve=agentic_cfg.get("top_k_per_query", 10),
        re_rank_strategy="llm",
        top_n=3,
    )

    print(f"\n{'='*60}")
    print(f"Q: {question}")
    print(f"Config: k={rag._k}, rerank=llm, top_n=3")
    print(f"{'='*60}")

    result = rag.query(question)

    print(f"\n{result['answer']}\n")
    print(f"{'─'*60}")
    print(f"Retrieved: {result['k_retrieved']} chunks → Re-ranked → Top {len(result['top_chunks'])} used")
    if result['top_chunks']:
        sources = {c.metadata.get('file_name', '?') for c in result['top_chunks']}
        print(f"Sources: {', '.join(sorted(sources))}")
    print()


def cmd_interactive():
    """Interactive Q&A with the optimized RAG."""
    from src.core.optimized_rag import OptimizedRAG
    from src.core.config import Config

    embedder, store, generator, cfg = _get_components()
    agentic_cfg = cfg.get("agentic", {})

    rag = OptimizedRAG(
        embedder, store, generator,
        k_retrieve=agentic_cfg.get("top_k_per_query", 10),
        re_rank_strategy="llm",
        top_n=3,
    )

    print(f"\n2-Stage RAG Interactive Mode")
    print(f"Vector DB: {store.count()} chunks")
    print(f"Pipeline: Embed → Retrieve K={rag._k} → Re-rank → Top 3 → DeepSeek")
    print(f"Type 'quit' to exit.\n")

    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        print("Searching...")
        result = rag.query(q)
        print(f"\n{result['answer']}\n")
        print(f"[{result['k_retrieved']} chunks → Top {len(result['top_chunks'])}]\n")


def cmd_evaluate():
    """Run 1000+ evaluation iterations to find optimal params."""
    from src.core.config import Config
    from src.core.rag_evaluator import RAGEvaluator, TestGenerator
    from src.embeddings.bge_embedder import BGEEmbedder
    from src.stores.chroma_store import ChromaStore
    from src.generators.deepseek_generator import DeepSeekGenerator

    print("Generating test queries...")
    docs_dir = os.path.join(ROOT, "data", "documents")

    cfg = Config.from_yaml(_CFG_PATH)
    generator = DeepSeekGenerator(cfg.get_component_config("generators", "deepseek"))
    test_gen = TestGenerator(generator)
    queries = test_gen.generate(docs_dir, num_questions=100)
    print(f"  Generated {len(queries)} test queries")

    def rag_factory(k, rerank, top_n):
        from src.core.optimized_rag import OptimizedRAG
        embedder = BGEEmbedder(cfg.get_component_config("embeddings", "bge"))
        store = ChromaStore(cfg.get_component_config("stores", "chroma"))
        gen = DeepSeekGenerator(cfg.get_component_config("generators", "deepseek"))
        return OptimizedRAG(embedder, store, gen,
                            k_retrieve=k, re_rank_strategy=rerank, top_n=top_n)

    evaluator = RAGEvaluator(rag_factory, queries)

    print(f"\nRunning grid search (1000+ evaluations)...")
    print(f"  K values: [5, 8, 10, 12, 15, 20]")
    print(f"  Re-rank strategies: [keyword, llm, hybrid]")
    print(f"  Top-N: [2, 3, 5]")
    print()

    best, summary = evaluator.grid_search(
        k_values=[5, 8, 10, 12, 15, 20],
        rerank_strategies=["keyword", "llm", "hybrid"],
        top_n_values=[2, 3, 5],
        total_iterations=1000,
    )

    # Export results
    results_path = os.path.join(ROOT, "data", "eval_results.json")
    evaluator.export_results(summary, results_path)

    # Print summary
    print(f"\n{'='*60}")
    print(f"EVALUATION COMPLETE")
    print(f"{'='*60}")
    print(f"Total evaluations: {summary['total_evaluations']}")
    print(f"Configs tested: {summary['total_configs_tested']}")
    print(f"\nBEST CONFIGURATION:")
    print(f"  K (retrieve):    {best.config['k']}")
    print(f"  Re-rank:         {best.config['rerank']}")
    print(f"  Top-N (to LLM):  {best.config['top_n']}")
    print(f"  Recall:          {best.avg_keyword_recall:.1%}")
    print(f"  Pass@70%:        {best.pass_at_70:.1%}")
    print(f"  Pass@90%:        {best.pass_at_90:.1%}")
    print(f"  Avg latency:     {best.avg_latency_ms:.0f}ms")
    print(f"\nFull results: {results_path}")

    # Print top 5 configs
    print(f"\nTop 5 Configurations:")
    for i, r in enumerate(summary["all_results"][:5]):
        c = r["config"]
        print(f"  {i+1}. k={c['k']}, rerank={c['rerank']}, top_n={c['top_n']} "
              f"→ recall={r['recall']:.1%}, pass70={r['pass70']:.1%}")


def cmd_best():
    """Show best parameters from previous evaluation."""
    results_path = os.path.join(ROOT, "data", "eval_results.json")
    if not os.path.exists(results_path):
        print("No evaluation results found. Run: run_py311.bat evaluate")
        return

    data = json.loads(open(results_path, encoding="utf-8").read())
    print(f"\nBest Configuration (from {data['total_evaluations']} evaluations):")
    print(f"  K (retrieve):    {data['best_config']['k']}")
    print(f"  Re-rank:         {data['best_config']['rerank']}")
    print(f"  Top-N (to LLM):  {data['best_config']['top_n']}")
    print(f"  Recall:          {data['best_recall']:.1%}")
    print(f"  Pass@70%:        {data['best_pass_at_70']:.1%}")

    print(f"\nAll results ranked:")
    for r in data["all_results"][:10]:
        c = r["config"]
        print(f"  k={c['k']}, rerank={c['rerank']}, top_n={c['top_n']} "
              f"→ recall={r['recall']:.1%} pass70={r['pass70']:.1%}")


def print_usage():
    print("""
2-Stage RAG Knowledge Base
  run_py311.bat ingest          Anonymize + index all documents
  run_py311.bat query "text"    Ask a single question
  run_py311.bat interactive     Interactive Q&A mode
  run_py311.bat evaluate        1000+ param optimization
  run_py311.bat best            Show best params
""")


if __name__ == "__main__":
    args = sys.argv[1:]

    if not args:
        print_usage()
    elif args[0] == "ingest":
        cmd_ingest()
    elif args[0] == "query":
        if len(args) < 2:
            print("Usage: run_py311.bat query \"your question\"")
        else:
            cmd_query(" ".join(args[1:]))
    elif args[0] == "interactive":
        cmd_interactive()
    elif args[0] == "evaluate":
        cmd_evaluate()
    elif args[0] == "best":
        cmd_best()
    elif args[0] in ("-h", "--help", "help"):
        print_usage()
    else:
        cmd_query(" ".join(args))
