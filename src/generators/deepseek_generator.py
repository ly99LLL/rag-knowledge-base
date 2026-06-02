from __future__ import annotations
"""DeepSeek API generator — OpenAI-compatible, excellent Chinese support.

Requires: DEEPSEEK_API_KEY environment variable (or set in config).
"""

import logging
import os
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

    # ── lazy client ────────────────────────────────────────────────

    @property
    def client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError:
                raise ImportError(
                    "openai package is required. Install with: pip install openai"
                )

            api_key_env = self.config.get("api_key_env", "DEEPSEEK_API_KEY")
            api_key = os.environ.get(api_key_env, "")
            if not api_key:
                raise ValueError(
                    f"DeepSeek API key not found. "
                    f"Set the {api_key_env} environment variable."
                )

            base_url = self.config.get("base_url", "https://api.deepseek.com")
            self._client = OpenAI(api_key=api_key, base_url=base_url)

        return self._client

    # ── generate ───────────────────────────────────────────────────

    def generate(self, query: str, chunks: list[Chunk]) -> str:
        # Build context from chunks
        context_parts: list[str] = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.metadata.get("source", chunk.metadata.get("file_name", "unknown"))
            context_parts.append(f"[片段 {i}] (来源: {source})\n{chunk.content}")

        context = "\n\n---\n\n".join(context_parts)

        system_prompt = self.config.get(
            "system_prompt",
            "你是一个知识库助手，请根据提供的文档片段回答用户问题。",
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"以下是从知识库中检索到的相关文档片段：\n\n"
                    f"{context}\n\n"
                    f"---\n\n"
                    f"用户问题：{query}\n\n"
                    f"请根据以上资料回答问题。如果资料中没有相关信息，请如实告知。"
                ),
            },
        ]

        model = self.config.get("model", "deepseek-chat")
        max_tokens = int(self.config.get("max_tokens", 2000))
        temperature = float(self.config.get("temperature", 0.7))

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            answer = response.choices[0].message.content or ""
            return answer

        except Exception as exc:
            logger.error("DeepSeek API call failed: %s", exc)
            # Fallback: return retrieved chunks as-is
            fallback = "⚠️ LLM 生成失败，以下是检索到的相关内容：\n\n"
            fallback += "\n\n---\n\n".join(
                f"**片段 {i}**: {c.content[:300]}..." for i, c in enumerate(chunks, 1)
            )
            return fallback

    # ── Agentic RAG helper methods ────────────────────────────────

    def generate_raw(self, prompt: str) -> str:
        """Generate a raw response from a single prompt (no RAG context).

        Used by the Agentic RAG for planning, reflection, verification, etc.
        """
        model = self.config.get("model", "deepseek-chat")
        max_tokens = int(self.config.get("max_tokens", 1000))
        temperature = 0.3  # Lower temperature for structured agent tasks

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            logger.error("DeepSeek raw generation failed: %s", exc)
            return "NONE"

    def generate_with_messages(self, messages: list[dict]) -> str:
        """Generate from a pre-built message list.

        Used by the synthesizer which constructs its own system + user prompts.
        """
        model = self.config.get("model", "deepseek-chat")
        max_tokens = int(self.config.get("max_tokens", 2000))
        temperature = float(self.config.get("temperature", 0.7))

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            logger.error("DeepSeek generation with messages failed: %s", exc)
            return "生成失败，请检查 API 连接。"
