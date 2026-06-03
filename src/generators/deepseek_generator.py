from __future__ import annotations
"""DeepSeek API generator — OpenAI-compatible, excellent Chinese support.

Features:
    - Auto-load API key from .env or environment
    - 60s timeout to prevent hanging
    - Graceful fallback on any error
    - Connection retry (2 attempts)
"""

import logging
import os
import time
from pathlib import Path
from typing import Any

from .base import BaseGenerator
from ..core.document import Chunk
from ..core.registry import Registry

logger = logging.getLogger(__name__)


@Registry.register_generator("deepseek")
class DeepSeekGenerator(BaseGenerator):
    """Generate answers using DeepSeek's chat API (OpenAI-compatible)."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self._client = None
        self._client_error: str = ""

    # ── lazy client (never throws) ────────────────────────────────

    @property
    def client(self):
        if self._client is None and not self._client_error:
            try:
                from openai import OpenAI
            except ImportError:
                self._client_error = "openai package not installed"
                return None

            api_key_env = self.config.get("api_key_env", "DEEPSEEK_API_KEY")
            api_key = os.environ.get(api_key_env, "")

            if not api_key:
                api_key = self._load_from_dotenv(api_key_env)

            if not api_key:
                self._client_error = f"API key not found ({api_key_env})"
                return None

            base_url = self.config.get("base_url", "https://api.deepseek.com")
            self._client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=30.0,  # 30 second timeout per call
                max_retries=0,  # no auto-retry (we handle it in _call_api)
            )

        return self._client

    def is_ready(self) -> bool:
        """Check if the client is ready to use."""
        return self.client is not None

    def get_error(self) -> str:
        """Get the error message if client is not ready."""
        if self._client is None:
            self.client  # trigger init
        return self._client_error

    @staticmethod
    def _load_from_dotenv(key: str) -> str:
        for search_dir in [Path.cwd(), Path(__file__).resolve().parents[2]]:
            env_file = search_dir / ".env"
            if env_file.exists():
                try:
                    for line in env_file.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            if k.strip() == key:
                                logger.info("Loaded %s from %s", key, env_file)
                                return v.strip().strip('"').strip("'")
                except Exception:
                    pass
        return ""

    # ── safe API call helper ─────────────────────────────────────

    def _call_api(self, messages: list[dict], max_tokens: int = 2000,
                  temperature: float = 0.7) -> str:
        """Call the API with retry and timeout. Never throws."""
        if not self.is_ready():
            return f"[API 未就绪: {self._client_error}]"

        model = self.config.get("model", "deepseek-chat")

        for attempt in range(2):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                return response.choices[0].message.content or ""

            except Exception as exc:
                err_msg = str(exc)[:300]
                logger.warning("API attempt %d failed: %s", attempt + 1, err_msg)
                if attempt == 0:
                    time.sleep(1.5)  # brief wait before retry

        return f"[API 调用失败，请稍后重试]"

    # ── generate ─────────────────────────────────────────────────

    def generate(self, query: str, chunks: list[Chunk]) -> str:
        if not chunks:
            return "知识库中没有找到相关信息。"

        # Build context
        context_parts: list[str] = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.metadata.get("source", chunk.metadata.get("file_name", "unknown"))
            # limit context per chunk to avoid token overflow
            content = chunk.content[:800]
            context_parts.append(f"[{i}] ({source})\n{content}")

        context = "\n\n---\n\n".join(context_parts)

        system_prompt = self.config.get(
            "system_prompt",
            "你是一个知识库助手，请根据提供的文档片段回答用户问题。",
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": (
                f"参考资料：\n\n{context}\n\n---\n\n问题：{query}\n\n"
                f"请根据以上资料回答。资料中没有的信息请如实告知。"
            )},
        ]

        max_tokens = int(self.config.get("max_tokens", 2000))
        temperature = float(self.config.get("temperature", 0.7))

        result = self._call_api(messages, max_tokens, temperature)

        # If API failed, show retrieved chunks as fallback
        if result.startswith("[API"):
            fallback = f"⚠️ {result}\n\n以下是检索到的相关内容：\n\n"
            fallback += "\n\n---\n\n".join(
                f"**片段 {i}**: {c.content[:300]}"
                for i, c in enumerate(chunks[:5], 1)
            )
            return fallback

        return result

    # ── Agentic RAG helpers ──────────────────────────────────────

    def generate_raw(self, prompt: str) -> str:
        """Generate a raw response from a single prompt (for agents)."""
        messages = [{"role": "user", "content": prompt}]
        result = self._call_api(messages, max_tokens=600, temperature=0.3)
        return result if result else "NONE"

    def generate_with_messages(self, messages: list[dict]) -> str:
        """Generate from a pre-built message list (for synthesizer)."""
        max_tokens = int(self.config.get("max_tokens", 2000))
        temperature = float(self.config.get("temperature", 0.7))
        return self._call_api(messages, max_tokens, temperature)
