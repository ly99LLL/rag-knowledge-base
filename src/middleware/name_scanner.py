"""Comprehensive Chinese name scanner — detects names across entire corpus.

Strategy:
    1. Regex-based detection with common surnames (百家姓 top 200+)
    2. Context-based detection (title suffixes like 老师, 同学, 朋友)
    3. Frequency analysis (repeated 2-4 char patterns that look like names)
    4. Heuristic: names appearing in social contexts are more likely real

This runs BEFORE the main anonymizer to build a complete name map.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

# Extended surname list (top 200+ Chinese surnames)
_SURNAMES = (
    "王李张刘陈杨黄赵周吴徐孙马胡朱郭何罗高林郑梁谢唐许冯宋韩邓彭曹曾田萧潘袁"
    "蔡蒋余于杜叶程魏苏吕丁任卢姚沈钟姜崔谭陆范汪廖石金贾夏韦付方白邹孟熊秦邱"
    "江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤温康施文牛樊葛邢安"
    "齐易乔伍庞颜倪庄聂章鲁岳翟殷詹申欧耿关兰芦俞焦凌纪靳盛童欧甄项曲成游阳裴"
    "席卫查屈鲍覃霍隋甘戎祖吉缪司应台僧桑荆谌盖蒙栾桂邬晏寇厉时耿翟"
)

# Common given-name characters
_GIVEN_CHARS = r"[一-鿿]"

# Context words that suggest the preceding 2-4 chars might be a name
_NAME_CONTEXT = (
    "老师", "教授", "同学", "朋友", "舍友", "室友", "部长", "主席",
    "说", "认为", "觉得", "告诉", "和", "跟", "找", "见", "认识", "联系",
    "是", "在", "让", "给", "带", "帮", "叫", "请", "约", "问",
    "回复", "回答", "通知", "提到", "打招呼", "介绍",
)

# Names to never anonymize (celebrities, historical figures, etc.)
_NAME_WHITELIST: set[str] = set()


class NameScanner:
    """Scan a text corpus to find potential Chinese personal names.

    Usage:
        scanner = NameScanner()
        scanner.scan_directory("/path/to/docs")
        names = scanner.get_detected_names()  # → list of (name, count)
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self._config = config or {}
        self._whitelist: set[str] = set(self._config.get("whitelist", []))
        self._blacklist: set[str] = set(self._config.get("blacklist", []))

        # name → occurrence count
        self._name_counts: Counter[str] = Counter()
        # name → set of files it appears in
        self._name_files: dict[str, set[str]] = {}

        # Build regex patterns
        self._surname_class = f"[{_SURNAMES}]"
        self._re_name_2char = re.compile(
            f"{self._surname_class}{_GIVEN_CHARS}(?![一-鿿])"
        )
        self._re_name_3char = re.compile(
            f"{self._surname_class}{_GIVEN_CHARS}{_GIVEN_CHARS}(?![一-鿿])"
        )

    # ── public API ──────────────────────────────────────────────────

    def scan_file(self, file_path: str | Path) -> list[str]:
        """Scan a single file and return detected names."""
        path = Path(file_path)
        text = path.read_text(encoding="utf-8", errors="ignore")
        return self._extract_names(text, str(path))

    def scan_directory(self, directory: str | Path) -> list[tuple[str, int]]:
        """Scan all .txt/.md files in a directory.

        Returns list of (name, count) sorted by frequency descending.
        """
        directory = Path(directory)
        for file_path in sorted(directory.glob("**/*")):
            if file_path.suffix.lower() not in (".txt", ".md", ".markdown"):
                continue
            self.scan_file(file_path)

        return self.get_detected_names()

    def scan_text(self, text: str, source: str = "unknown") -> list[str]:
        """Scan raw text for names."""
        return self._extract_names(text, source)

    def get_detected_names(self) -> list[tuple[str, int]]:
        """Return (name, count) sorted by frequency descending."""
        filtered = [
            (name, count)
            for name, count in self._name_counts.most_common()
            if name not in self._whitelist and name not in self._blacklist
        ]
        return filtered

    def get_mapping(self, fake_name_pool: list[str]) -> dict[str, str]:
        """Build a real-name → fake-name mapping using the fake pool.

        Names are assigned deterministic fake names based on frequency rank.
        """
        detected = self.get_detected_names()
        mapping: dict[str, str] = {}

        for i, (real_name, _) in enumerate(detected):
            fake_idx = i % len(fake_name_pool)
            base = fake_name_pool[fake_idx]
            # If we've exhausted the pool, add a numeric suffix
            if i >= len(fake_name_pool):
                cycle = i // len(fake_name_pool)
                mapping[real_name] = f"{base}{cycle + 1}"
            else:
                mapping[real_name] = base

        return mapping

    # ── internals ───────────────────────────────────────────────────

    def _extract_names(self, text: str, source: str) -> list[str]:
        """Find all potential Chinese names in text."""
        found: list[str] = []

        # Method 1: Pure regex — surname + 1-2 given chars
        for pattern in (self._re_name_3char, self._re_name_2char):
            for match in pattern.finditer(text):
                name = match.group(0)
                # Filter: 3-char names that are likely common phrases
                if len(name) == 3 and self._is_common_phrase(name):
                    continue
                if name not in self._whitelist and name not in self._blacklist:
                    found.append(name)

        # Method 2: Context-based — name + context word
        for context_word in _NAME_CONTEXT:
            # Pattern: potential name followed by context word
            ctx_pat = re.compile(
                f"({self._surname_class}{_GIVEN_CHARS}{{1,2}})(?:{context_word})"
            )
            for match in ctx_pat.finditer(text):
                name = match.group(1)
                if name not in self._whitelist and name not in self._blacklist:
                    found.append(name)

        for name in found:
            self._name_counts[name] += 1
            if name not in self._name_files:
                self._name_files[name] = set()
            self._name_files[name].add(source)

        return found

    @staticmethod
    def _is_common_phrase(text: str) -> bool:
        """Filter out common 3-char phrases that regex might catch."""
        common = {
            "不知道", "是不是", "所以说", "但是", "然后", "就是",
            "可以", "因为", "所以", "不过", "而且", "如果",
            "什么样", "这个", "那个", "哪个", "怎么", "为什么",
            "每一个", "有一种", "真正的", "其实是",
            "并没有", "就是说", "主要是", "尤其是",
        }
        return text in common

    # ── stats ───────────────────────────────────────────────────────

    def print_report(self) -> None:
        """Print a report of detected names."""
        detected = self.get_detected_names()
        print(f"\n{'='*60}")
        print(f"Name Scanner Report — {len(detected)} unique names detected")
        print(f"{'='*60}")
        print(f"{'Name':<10} {'Count':>6}  {'Files':<}")
        print(f"{'-'*40}")
        for name, count in detected[:50]:
            files = self._name_files.get(name, set())
            print(f"{name:<10} {count:>6}  {len(files)} files")
        if len(detected) > 50:
            print(f"... and {len(detected) - 50} more names")
