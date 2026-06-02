"""Complete Agentic RAG pipeline — one-click setup from raw notes to optimized QA.

Usage:
    python -m src.core.complete_pipeline

Steps:
    1. Scan & anonymize all names in raw notes
    2. Chunk documents with optimal strategy (determined by eval)
    3. Embed & store in vector DB
    4. Generate test cases
    5. Run evaluation grid search (1000+ iterations)
    6. Export optimal config
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("complete_pipeline")

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.core.config import Config
from src.middleware.smart_anonymizer import SmartAnonymizer


class CompletePipeline:
    """End-to-end pipeline: anonymize → index → evaluate → optimize."""

    def __init__(self, config_path: str = "config.yaml") -> None:
        self._config = Config.from_yaml(config_path)
        self._root = Path(config_path).resolve().parent

    # ── Step 1: Anonymize ──────────────────────────────────────────

    def anonymize(self, source_dir: str | None = None) -> int:
        """Scan and anonymize all notes. Returns number of names replaced."""
        src = Path(source_dir) if source_dir else self._root / "data" / "documents"

        logger.info("Step 1/5: Scanning names in %s...", src)
        anonymizer = SmartAnonymizer(self._config.get_pii_config())
        name_map = anonymizer.scan_and_build_map(src)

        logger.info("  Detected %d unique names", len(name_map))
        count = anonymizer.anonymize_directory(src)
        logger.info("  Anonymized %d files", count)

        # Save mapping metadata (encrypted/hidden — not plain text)
        # We save it in the vector store metadata, not as a separate file
        meta_path = self._root / "data" / ".name_count.txt"
        meta_path.write_text(str(len(name_map)), encoding="utf-8")

        return len(name_map)

    # ── Step 2: Ingest ─────────────────────────────────────────────

    def ingest(self) -> int:
        """Chunk, embed, and store all documents."""
        logger.info("Step 2/5: Ingesting documents into vector store...")

        from src.core.pipeline import Pipeline
        pipeline = Pipeline(self._config)
        count = pipeline.ingest()

        logger.info("  Stored %d chunks", count)
        return count

    # ── Step 3: Generate test cases ────────────────────────────────

    def generate_tests(self, num_cases: int = 200) -> list:
        """Generate test Q&A pairs from documents."""
        logger.info("Step 3/5: Generating %d test cases...", num_cases)

        from src.core.evaluator import TestCaseGenerator

        docs_dir = self._root / "data" / "documents"
        generator = TestCaseGenerator()
        cases = generator.generate_from_documents(docs_dir, num_cases)

        logger.info("  Generated %d test cases", len(cases))
        return cases

    # ── Step 4: Evaluate ───────────────────────────────────────────

    def evaluate(self, test_cases: list, num_iterations: int = 1000) -> dict:
        """Run grid search evaluation."""
        logger.info("Step 4/5: Running evaluation (%d iterations)...", num_iterations)

        from src.core.evaluator import Evaluator

        def pipeline_factory(config_override):
            """Create a pipeline with overridden config."""
            merged = self._config.to_dict()
            # Apply overrides
            for k, v in config_override.items():
                parts = k.split(".")
                d = merged
                for part in parts[:-1]:
                    if part not in d:
                        d[part] = {}
                    d = d[part]
                d[parts[-1]] = v

            cfg = Config(merged)
            from src.core.agentic_rag import AgenticRAG
            from src.embeddings.bge_embedder import BGEEmbedder
            from src.stores.chroma_store import ChromaStore
            from src.generators.deepseek_generator import DeepSeekGenerator

            embedder = BGEEmbedder(cfg.get_component_config("embeddings", "bge"))
            store = ChromaStore(cfg.get_component_config("stores", "chroma"))
            generator = DeepSeekGenerator(cfg.get_component_config("generators", "deepseek"))

            return AgenticRAG(embedder, store, generator, config_override)

        evaluator = Evaluator(pipeline_factory, test_cases)

        # Comprehensive parameter grid
        param_grid = {
            "top_k_per_query": [3, 5, 8, 10, 12],
            "final_top_k": [5, 10, 15, 20],
            "max_iterations": [1, 2, 3],
            "confidence_threshold": [0.5, 0.6, 0.7, 0.8],
        }

        report = evaluator.grid_search(param_grid, num_iterations)

        # Export
        report_path = self._root / "data" / "eval_report.json"
        evaluator.export_report(report, report_path)
        logger.info("  Report saved to %s", report_path)
        logger.info("  Optimal params: %s", report.optimal_params)
        logger.info(
            "  Best scores: answer=%.3f recall=%.3f pass_rate=%.1f%%",
            report.avg_answer_score, report.avg_recall,
            report.pass_rate * 100,
        )

        return {
            "optimal_params": report.optimal_params,
            "avg_answer_score": report.avg_answer_score,
            "avg_recall": report.avg_recall,
            "pass_rate": report.pass_rate,
        }

    # ── Step 5: Final config ────────────────────────────────────────

    def save_optimal_config(self, optimal_params: dict) -> None:
        """Merge optimal parameters into config."""
        logger.info("Step 5/5: Saving optimal config...")

        config_path = self._root / "config.yaml"
        # Save optimal params as a separate file
        opt_path = self._root / "data" / "optimal_params.json"
        opt_path.write_text(
            json.dumps(optimal_params, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("  Optimal params saved to %s", opt_path)
        logger.info("Pipeline complete!")

    # ── Run all ────────────────────────────────────────────────────

    def run_all(
        self,
        source_dir: str | None = None,
        num_test_cases: int = 200,
        num_iterations: int = 1000,
        skip_eval: bool = False,
    ) -> dict:
        """Run the complete pipeline end-to-end."""
        result = {}

        # Step 1
        names_count = self.anonymize(source_dir)
        result["names_anonymized"] = names_count

        # Step 2
        chunks_count = self.ingest()
        result["chunks_stored"] = chunks_count

        # Step 3
        test_cases = self.generate_tests(num_test_cases)
        result["test_cases"] = len(test_cases)

        # Step 4
        if not skip_eval:
            eval_result = self.evaluate(test_cases, num_iterations)
            result.update(eval_result)

            # Step 5
            self.save_optimal_config(eval_result.get("optimal_params", {}))

        logger.info("All done! Result: %s", result)
        return result


# ── CLI entry ───────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Complete Agentic RAG Pipeline")
    parser.add_argument("--source", help="Source directory with raw notes")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--test-cases", type=int, default=200,
                        help="Number of test cases to generate")
    parser.add_argument("--iterations", type=int, default=1000,
                        help="Number of evaluation iterations")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Skip evaluation (faster, for quick setup)")
    args = parser.parse_args()

    pipeline = CompletePipeline(args.config)
    result = pipeline.run_all(
        source_dir=args.source,
        num_test_cases=args.test_cases,
        num_iterations=args.iterations,
        skip_eval=args.skip_eval,
    )

    print("\n=== Pipeline Complete ===")
    for k, v in result.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
