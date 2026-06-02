"""Plugin registry — the extensibility engine.

Each component type has a typed registry.  Plugins register themselves
with a decorator and are looked up by name.  This is the only coupling
point between plugins and the rest of the system.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Type, TypeVar

if TYPE_CHECKING:
    from ..loaders.base import BaseLoader
    from ..chunkers.base import BaseChunker
    from ..embeddings.base import BaseEmbedder
    from ..stores.base import BaseStore
    from ..retrievers.base import BaseRetriever
    from ..generators.base import BaseGenerator
    from ..middleware.base import BaseMiddleware

T = TypeVar("T")


def _make_register(registry: dict[str, Type], name: str) -> Callable:
    """Return a decorator that registers *cls* under *name*."""

    def decorator(cls: Type) -> Type:
        registry[name] = cls
        return cls

    return decorator


class Registry:
    """Typed plugin registries.

    Usage:
        @Registry.register_loader("text")
        class TextLoader(BaseLoader): ...

        loader_cls = Registry.get_loader("text")
        loader = loader_cls(config)
    """

    _loaders: dict[str, Type[BaseLoader]] = {}
    _chunkers: dict[str, Type[BaseChunker]] = {}
    _embedders: dict[str, Type[BaseEmbedder]] = {}
    _stores: dict[str, Type[BaseStore]] = {}
    _retrievers: dict[str, Type[BaseRetriever]] = {}
    _generators: dict[str, Type[BaseGenerator]] = {}
    _middleware: dict[str, Type[BaseMiddleware]] = {}

    # ── decorator factories ─────────────────────────────────────────

    @classmethod
    def register_loader(cls, name: str) -> Callable:
        return _make_register(cls._loaders, name)

    @classmethod
    def register_chunker(cls, name: str) -> Callable:
        return _make_register(cls._chunkers, name)

    @classmethod
    def register_embedder(cls, name: str) -> Callable:
        return _make_register(cls._embedders, name)

    @classmethod
    def register_store(cls, name: str) -> Callable:
        return _make_register(cls._stores, name)

    @classmethod
    def register_retriever(cls, name: str) -> Callable:
        return _make_register(cls._retrievers, name)

    @classmethod
    def register_generator(cls, name: str) -> Callable:
        return _make_register(cls._generators, name)

    @classmethod
    def register_middleware(cls, name: str) -> Callable:
        return _make_register(cls._middleware, name)

    # ── getters ──────────────────────────────────────────────────────

    @classmethod
    def get_loader(cls, name: str) -> Type[BaseLoader]:
        return cls._get(cls._loaders, "loader", name)

    @classmethod
    def get_chunker(cls, name: str) -> Type[BaseChunker]:
        return cls._get(cls._chunkers, "chunker", name)

    @classmethod
    def get_embedder(cls, name: str) -> Type[BaseEmbedder]:
        return cls._get(cls._embedders, "embedder", name)

    @classmethod
    def get_store(cls, name: str) -> Type[BaseStore]:
        return cls._get(cls._stores, "store", name)

    @classmethod
    def get_retriever(cls, name: str) -> Type[BaseRetriever]:
        return cls._get(cls._retrievers, "retriever", name)

    @classmethod
    def get_generator(cls, name: str) -> Type[BaseGenerator]:
        return cls._get(cls._generators, "generator", name)

    @classmethod
    def get_middleware(cls, name: str) -> Type[BaseMiddleware]:
        return cls._get(cls._middleware, "middleware", name)

    # ── listing ──────────────────────────────────────────────────────

    @classmethod
    def list_loaders(cls) -> list[str]:
        return sorted(cls._loaders.keys())

    @classmethod
    def list_chunkers(cls) -> list[str]:
        return sorted(cls._chunkers.keys())

    @classmethod
    def list_embedders(cls) -> list[str]:
        return sorted(cls._embedders.keys())

    @classmethod
    def list_stores(cls) -> list[str]:
        return sorted(cls._stores.keys())

    @classmethod
    def list_retrievers(cls) -> list[str]:
        return sorted(cls._retrievers.keys())

    @classmethod
    def list_generators(cls) -> list[str]:
        return sorted(cls._generators.keys())

    @classmethod
    def list_middleware(cls) -> list[str]:
        return sorted(cls._middleware.keys())

    # ── internal ─────────────────────────────────────────────────────

    @classmethod
    def _get(cls, registry: dict, kind: str, name: str) -> Type:
        if name not in registry:
            available = sorted(registry.keys())
            raise KeyError(
                f"Unknown {kind} '{name}'. "
                f"Available: {available if available else '(none — did you import the plugin module?)'}"
            )
        return registry[name]
