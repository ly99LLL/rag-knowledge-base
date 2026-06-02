from __future__ import annotations
"""Pipeline orchestrator — the heart of the RAG system.

Two main pipelines:

    Ingest:  Document → [Middleware] → Loader → Chunker → Embedder → Store
    Query:   Question → [Middleware] → Embedder → Retriever → Generator → Answer

Middleware hooks are called before/after each stage where applicable.
"""


import logging
from pathlib import Path
from typing import List

from .config import Config
from .document import Chunk, Document
from .registry import Registry

from ..middleware.base import BaseMiddleware  # runtime: instantiated in _init_middleware

logger = logging.getLogger(__name__)


class Pipeline:
    """Orchestrate the full RAG pipeline — ingest documents and answer queries."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._middleware: list[BaseMiddleware] = []
        self._init_middleware()

    # ── ingest ───────────────────────────────────────────────────────

    def ingest(self, source_path: str | Path | None = None) -> int:
        """Ingest documents from *source_path* into the knowledge base.

        If *source_path* is None the configured directory loader source is used.

        Returns the number of chunks stored.
        """
        ingest_cfg = self._config.get_pipeline_ingest()

        # ── instantiate components ───────────────────────────────
        loader = self._make_loader(ingest_cfg["loader"], source_path)
        chunker = self._make_chunker(ingest_cfg["chunker"])
        embedder = self._make_embedder(ingest_cfg["embedder"])
        store = self._make_store(ingest_cfg["store"])

        # ── run pipeline ─────────────────────────────────────────
        documents: list[Document] = loader.load()

        for mw in self._middleware:
            documents = mw.after_load(documents)

        all_chunks: list[Chunk] = []
        for doc in documents:
            chunks = chunker.chunk(doc)
            all_chunks.extend(chunks)

        for mw in self._middleware:
            all_chunks = mw.after_chunk(all_chunks)

        if not all_chunks:
            logger.warning("No chunks produced — nothing to embed or store.")
            return 0

        texts = [chunk.content for chunk in all_chunks]
        embeddings = embedder.embed(texts)

        for chunk, embedding in zip(all_chunks, embeddings):
            chunk.embedding = embedding

        store.add(all_chunks)
        store.persist()

        logger.info(
            "Ingest complete: %d documents → %d chunks → stored in %r",
            len(documents),
            len(all_chunks),
            store,
        )
        return len(all_chunks)

    # ── query ────────────────────────────────────────────────────────

    def query(self, question: str) -> str:
        """Answer a question using the knowledge base (RAG)."""
        query_cfg = self._config.get_pipeline_query()
        top_k: int = query_cfg.get("top_k", 5)

        embedder = self._make_embedder(query_cfg["embedder"])
        retriever = self._make_retriever(query_cfg["retriever"])
        generator = self._make_generator(query_cfg["generator"])

        # middleware: before_query
        for mw in self._middleware:
            question = mw.before_query(question)

        query_vector = embedder.embed_query(question)
        chunks = retriever.retrieve(query_vector, top_k=top_k)

        if not chunks:
            answer = "知识库中没有找到相关信息。"
        else:
            answer = generator.generate(question, chunks)

        # middleware: after_generate
        for mw in self._middleware:
            answer = mw.after_generate(answer)

        return answer

    def retrieve_only(self, question: str, top_k: int | None = None) -> list[Chunk]:
        """Retrieve relevant chunks without generating an answer."""
        query_cfg = self._config.get_pipeline_query()
        if top_k is None:
            top_k = query_cfg.get("top_k", 5)

        embedder = self._make_embedder(query_cfg["embedder"])
        retriever = self._make_retriever(query_cfg["retriever"])

        for mw in self._middleware:
            question = mw.before_query(question)

        query_vector = embedder.embed_query(question)
        return retriever.retrieve(query_vector, top_k=top_k)

    # ── component factories ──────────────────────────────────────────

    def _make_loader(self, name: str, source_path: str | Path | None = None) -> BaseLoader:
        cls = Registry.get_loader(name)
        cfg = self._config.get_component_config("loaders", name)
        if source_path is not None:
            cfg = {**cfg, "source_path": str(source_path)}
        return cls(cfg)

    def _make_chunker(self, name: str) -> BaseChunker:
        cls = Registry.get_chunker(name)
        cfg = self._config.get_component_config("chunkers", name)
        return cls(cfg)

    def _make_embedder(self, name: str) -> BaseEmbedder:
        cls = Registry.get_embedder(name)
        cfg = self._config.get_component_config("embeddings", name)
        return cls(cfg)

    def _make_store(self, name: str) -> BaseStore:
        cls = Registry.get_store(name)
        cfg = self._config.get_component_config("stores", name)
        return cls(cfg)

    def _make_retriever(self, name: str) -> BaseRetriever:
        cls = Registry.get_retriever(name)
        cfg = self._config.get_component_config("retrievers", name)
        return cls(cfg)

    def _make_generator(self, name: str) -> BaseGenerator:
        cls = Registry.get_generator(name)
        cfg = self._config.get_component_config("generators", name)
        return cls(cfg)

    # ── middleware ────────────────────────────────────────────────────

    def _init_middleware(self) -> None:
        names = self._config.get_middleware_list()
        for name in names:
            try:
                cls = Registry.get_middleware(name)
                mw_cfg = {}
                if name == "pii_anonymizer":
                    mw_cfg = self._config.get_pii_config()
                instance = cls(mw_cfg)
                self._middleware.append(instance)
                logger.debug("Middleware loaded: %s", name)
            except (KeyError, Exception) as exc:
                logger.warning("Skipping middleware '%s': %s", name, exc)
