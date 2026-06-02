from __future__ import annotations
"""Configuration loader with sensible defaults.

All components are configured via YAML. The loader provides cascading defaults:
    built-in defaults → config.yaml → environment variable overrides
"""

from pathlib import Path
from typing import Any

import yaml


# ── Built-in defaults (always available) ──────────────────────────────

_DEFAULTS: dict[str, Any] = {
    "pipeline": {
        "ingest": {
            "loader": "directory",
            "chunker": "recursive",
            "embedder": "bge",
            "store": "chroma",
        },
        "query": {
            "embedder": "bge",
            "retriever": "simple",
            "generator": "deepseek",
            "top_k": 5,
        },
    },
    "loaders": {
        "directory": {
            "source_dir": "./data/documents",
            "recursive": True,
            "extensions": [".txt", ".md", ".pdf"],
        },
        "text": {
            "encoding": "utf-8",
        },
    },
    "chunkers": {
        "recursive": {
            "chunk_size": 500,
            "chunk_overlap": 50,
        },
        "markdown": {
            "min_chunk_size": 100,
        },
    },
    "embeddings": {
        "bge": {
            "model_name": "BAAI/bge-small-zh-v1.5",
            "device": "cpu",
        },
    },
    "stores": {
        "chroma": {
            "persist_dir": "./data/vectors",
            "collection_name": "knowledge_base",
        },
    },
    "retrievers": {
        "simple": {},
    },
    "generators": {
        "deepseek": {
            "model": "deepseek-chat",
            "api_key_env": "DEEPSEEK_API_KEY",
            "base_url": "https://api.deepseek.com",
            "max_tokens": 2000,
            "temperature": 0.7,
            "system_prompt": (
                "你是一个知识库助手，请根据提供的文档片段回答用户问题。"
                "只根据提供的资料回答，不要编造信息。"
                "如果资料中没有相关信息，请如实告知。"
            ),
        },
    },
    "pii": {
        "enabled": True,
        "auto_detect": True,
        "name_mapping": {},
        "fake_name_pool": [
            "小明", "小红", "小刚", "小丽", "小华", "小芳", "小宇", "小雪",
            "小军", "小婷", "小伟", "小敏", "小龙", "小燕", "阿杰", "阿玲",
        ],
    },
    "middleware": [
        "pii_anonymizer",
        "text_cleaner",
    ],
}


class Config:
    """Centralised configuration loaded from a YAML file.

    Usage:
        cfg = Config.from_yaml("config.yaml")
        top_k = cfg.get("pipeline.query.top_k", 5)
        chunk_size = cfg.get("chunkers.recursive.chunk_size", 500)
    """

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        self._data: dict[str, Any] = data or {}

    # ── factory ──────────────────────────────────────────────────────

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        path = Path(path)
        merged = _deep_merge(_DEFAULTS, {})
        if path.exists():
            with open(path, "r", encoding="utf-8") as fh:
                user = yaml.safe_load(fh) or {}
            merged = _deep_merge(merged, user)
        return cls(merged)

    @classmethod
    def defaults(cls) -> "Config":
        """Return a config with only built-in defaults (no file)."""
        return cls(_deep_merge(_DEFAULTS, {}))

    # ── dotted access ────────────────────────────────────────────────

    def get(self, dotted_key: str, default: Any = None) -> Any:
        """Walk into nested dicts with dot notation.

        Example:
            cfg.get("pipeline.query.top_k") → 5
        """
        node: Any = self._data
        for part in dotted_key.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return default
        return node

    def get_pipeline_ingest(self) -> dict[str, str]:
        return self.get("pipeline.ingest", {})

    def get_pipeline_query(self) -> dict[str, Any]:
        return self.get("pipeline.query", {})

    def get_component_config(self, component_type: str, name: str) -> dict[str, Any]:
        """Get the config block for a named component.

        Example:
            cfg.get_component_config("embeddings", "bge")
            → {"model_name": "BAAI/bge-small-zh-v1.5", "device": "cpu"}
        """
        return self.get(f"{component_type}.{name}", {})

    def get_middleware_list(self) -> list[str]:
        return self.get("middleware", [])

    def get_pii_config(self) -> dict[str, Any]:
        return self.get("pii", {})

    def is_pii_enabled(self) -> bool:
        return self.get("pii.enabled", False)

    # ── helpers ──────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return self._data

    def __repr__(self) -> str:
        return f"Config(keys={list(self._data.keys())})"


# ── internal utilities ────────────────────────────────────────────────


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base*.  Returns a new dict."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result
