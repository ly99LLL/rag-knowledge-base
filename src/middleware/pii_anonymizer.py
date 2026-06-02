from __future__ import annotations
"""Chinese name detection & replacement middleware.

Runs during both ingest (after_load) and query (after_generate) pipelines.

Strategy:
    1. Config can provide explicit mappings: {"张三": "小明"}
    2. Auto-detect uses regex patterns for common Chinese names (2-4 chars)
    3. Same source name always maps to the same fake name (deterministic)
    4. Mapping is stored so we can reverse it in generated answers if desired
"""

import hashlib
import logging
import re
from typing import Any, Dict, List

from .base import BaseMiddleware
from ..core.document import Chunk, Document
from ..core.registry import Registry

logger = logging.getLogger(__name__)

# ── Chinese name detection patterns ───────────────────────────────────

# Common Chinese surnames (百家姓 top 100)
_SURNAMES = (
    "王李张刘陈杨黄赵周吴徐孙马胡朱郭何罗高林郑梁谢唐许冯宋韩邓彭曹曾田萧潘袁"
    "蔡蒋余于杜叶程魏苏吕丁任卢姚沈钟姜崔谭陆范汪廖石金贾夏韦付方白邹孟熊秦邱"
    "江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤"
)

# Pattern: surname + 1-2 given-name chars, total 2-4 chars
# Also catches reduplicated given names like 张明明, 李婷婷
_RE_CHINESE_NAME = re.compile(
    rf"[{_SURNAMES}]"          # surname
    r"[一-龥]"         # given name char 1
    r"[一-龥]?"        # given name char 2 (optional)
    r"(?!一-龥)"       # not followed by another Chinese char (avoid matching long phrases)
)

# Common given-name reduplication: 张明明, 李婷婷, etc.
_RE_REDUP_NAME = re.compile(
    rf"[{_SURNAMES}]"
    r"([一-龥])\1"     # same char repeated
    r"(?!一-龥)"
)


@Registry.register_middleware("pii_anonymizer")
class PIIAnonymizer(BaseMiddleware):
    """Detect and replace Chinese personal names in documents.

    Config keys (under `pii:` in config.yaml):
        enabled: bool
        auto_detect: bool
        name_mapping: dict  — explicit real → fake mappings
        fake_name_pool: list[str]
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self._enabled = config.get("enabled", True)
        self._auto_detect = config.get("auto_detect", True)

        # Build the mapping table: real_name → fake_name
        self._name_map: dict[str, str] = {}
        self._reverse_map: dict[str, str] = {}  # fake → real

        # Load explicit mappings from config
        for real, fake in config.get("name_mapping", {}).items():
            self._name_map[real] = fake
            self._reverse_map[fake] = real

        # Fake name pool for auto-detected names
        self._fake_pool: list[str] = config.get("fake_name_pool", [
            "小明", "小红", "小刚", "小丽", "小华", "小芳", "小宇", "小雪",
        ])
        self._fake_index: int = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ── ingest hooks ──────────────────────────────────────────────

    def after_load(self, documents: list[Document]) -> list[Document]:
        if not self._enabled:
            return documents

        for doc in documents:
            doc.content = self._anonymize(doc.content)
            doc.metadata["pii_anonymized"] = True

        return documents

    def after_chunk(self, chunks: list[Chunk]) -> list[Chunk]:
        if not self._enabled:
            return chunks

        for chunk in chunks:
            chunk.content = self._anonymize(chunk.content)

        return chunks

    # ── query hooks ────────────────────────────────────────────────

    def after_generate(self, answer: str) -> str:
        """Optionally reverse anonymization in the final answer.

        By default we do NOT reverse — the fake names stay in output
        for privacy.  Set pii.reverse_in_output: true to restore.
        """
        if not self._enabled:
            return answer

        reverse = self.config.get("reverse_in_output", False)
        if reverse and self._reverse_map:
            answer = self._deanonymize(answer)
        return answer

    # ── name mapping ─────────────────────────────────────────────

    def _anonymize(self, text: str) -> str:
        """Replace all detected names with fake ones."""
        if not text:
            return text

        # First pass: explicit mappings
        for real, fake in self._name_map.items():
            text = text.replace(real, fake)

        # Second pass: auto-detect unknown names
        if self._auto_detect:
            text = self._auto_anonymize(text)

        return text

    def _auto_anonymize(self, text: str) -> str:
        """Find Chinese-name-like patterns and replace them."""
        # Collect all potential names
        found_names: set[str] = set()

        for match in _RE_CHINESE_NAME.finditer(text):
            name = match.group(0)
            # Skip names we already have in explicit mapping
            if name not in self._name_map:
                found_names.add(name)

        # Also check reduplication pattern
        for match in _RE_REDUP_NAME.finditer(text):
            name = match.group(0)
            if name not in self._name_map:
                found_names.add(name)

        # Assign fake names deterministically
        for name in sorted(found_names, key=len, reverse=True):
            if name not in self._name_map:
                fake = self._next_fake_name(name)
                self._name_map[name] = fake
                self._reverse_map[fake] = name

        # Replace in text
        for real, fake in self._name_map.items():
            text = text.replace(real, fake)

        return text

    def _deanonymize(self, text: str) -> str:
        """Restore real names from fake names."""
        for fake, real in self._reverse_map.items():
            text = text.replace(fake, real)
        return text

    def _next_fake_name(self, real_name: str) -> str:
        """Get a deterministic fake name for *real_name*.

        Uses a hash so the same real name always maps to the same fake name,
        even across runs, as long as the fake pool hasn't changed.
        """
        h = hashlib.md5(real_name.encode()).digest()
        idx = int.from_bytes(h[:4], "big") % len(self._fake_pool)
        return self._fake_pool[idx]

    # ── introspection ──────────────────────────────────────────

    def get_mapping(self) -> dict[str, str]:
        """Return the current real→fake mapping (for debugging)."""
        return dict(self._name_map)
