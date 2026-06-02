"""Smart PII anonymizer — multilayered name detection for personal journals.

Layers (ordered by confidence):
    L1: Explicit mapping (user-provided in config)
    L2: Context-anchored detection (name + social verb/role)
    L3: Frequency + cross-file analysis
    L4: Surname-regex with comprehensive stoplist

Key insight for personal journals: real names appear near social interaction
words like 说/告诉/觉得/和/跟/找/认识, and appear across multiple diary entries.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Any

# ── Extended surname list ────────────────────────────────────────────
_SURNAMES = (
    "王李张刘陈杨黄赵周吴徐孙马胡朱郭何罗高林郑梁谢唐许冯宋韩邓彭曹曾田萧潘袁"
    "蔡蒋余于杜叶程魏苏吕丁任卢姚沈钟姜崔谭陆范汪廖石金贾夏韦付方白邹孟熊秦邱"
    "江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤温康施文牛樊葛邢安"
    "齐易乔伍庞颜倪庄聂章鲁岳翟殷詹申欧耿关兰芦俞焦凌纪靳盛童欧甄项曲成游阳裴"
    "席卫查屈鲍覃霍隋甘戎祖吉缪司应台僧桑荆谌盖蒙栾桂邬晏寇厉时耿翟"
)

# ── Social context anchors (high confidence that preceding chars = name) ─
_SOCIAL_VERBS = ["说", "告诉", "觉得", "认为", "表示", "提到", "通知",
                  "回答", "回复", "解释", "建议", "邀请", "介绍", "推荐"]
_SOCIAL_PREPS = ["和", "跟", "找", "见", "认识", "联系", "帮", "带",
                 "让", "叫", "请", "约", "问", "给"]
_ROLE_TITLES = ["老师", "教授", "同学", "朋友", "舍友", "室友", "部长",
                "主席", "部长", "学长", "学姐", "学弟", "学妹", "同事",
                "领导", "老板", "经理", "主任"]

# ── Comprehensive non-name stoplist ─────────────────────────────────
# Words that match surname + 1-2 char pattern but are NOT names
_STOP_WORDS: set[str] = set("""
时候 现在 然后 就是 所以 但是 不过 而且 如果 因为 可以 这个 那个 哪个 怎么
什么样 为什么 每一个 是不是 有没有 能不能 会不会 行不行 可不可以 应不应该
并没有 就是说 主要是 尤其是 不仅是 不是说 总不能 还不如 还不如说
应用 项目 游戏 联系 方式 成功 成为 问题 东西 时间 方面 部分
应该 可能 需要 能够 开始 进行 完成 通过 发展 提高 增加 减少
感觉 发现 看到 听到 想到 做到 觉得 认识 了解 理解 明白 知道
过来 过去 起来 下来 出来 回来 进去 出去 上去 下去
一样 一起 一般 一些 一点 一定 一直 一切 一边 一会儿
没有 什么 怎么 怎么样 这么 那么 这样 那样 多么
还是 只是 可是 但是 却是 就是 也是 或是 还是说
不是 不能 不会 不想 不敢 不忍 不要 不可以 不可能
计算机 数据库 服务器 客户端 浏览器 网站 软件 硬件
自行车 电动车 摩托车 汽车 公交车 地铁 火车 飞机
手机 电脑 相机 耳机 手表 键盘 鼠标 屏幕 显示器
图书馆 教学楼 宿舍楼 食堂 操场 体育馆 实验室
北京 上海 广州 深圳 杭州 成都 武汉 南京 西安
今天 昨天 明天 后天 前天 上午 下午 晚上 早上 中午
星期 礼拜 下个 上个 这个 那个 哪天 那天 这天
多少 几个 很多 很少 一些 一点 全部 所有 每个
刚才 之前 之后 以前 以后 以来 至今 现在 暂时
别人 自己 我们 你们 他们 她们 它们 大家 谁
说话 做事 走路 跑步 骑车 开车 看书 写字 吃饭
睡觉 洗澡 上网 聊天 购物 旅游 游泳 打球 健身
视频 音乐 电影 电视 新闻 广告 文章 书籍 图片
中文 英文 日文 韩文 德文 法文 俄文 西班牙文
""".split())

# Additional 2-char patterns that look like names but are common words
_STOP_2CHAR: set[str] = set("""
可以 因为 所以 但是 而且 如果 不过 然后 就是 还是 只是 可是
没有 什么 怎么 这样 那样 这个 那个 哪个 这么 那么 一定 一直
已经 以后 以前 之后 之前 以上 以下 以来 至今 目前 现在 当时
可能 应该 需要 能够 能够 开始 进行 完成 通过 发展 提高 增加
感觉 发现 看到 听到 想到 做到 觉得 认识 了解 理解 知道 明白
一样 一起 一般 一些 一点 很多 很少 全部 所有 每个 一切
不是 不能 不会 不想 不敢 不要 必须 应该 能够 可以
别人 自己 我们 你们 他们 她们 它们 大家 有的 有些
""".split())


class SmartAnonymizer:
    """Multi-layered name detection and replacement for personal journals."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self._config = config or {}
        self._explicit_map: dict[str, str] = dict(
            self._config.get("name_mapping", {})
        )
        self._fake_pool: list[str] = self._config.get("fake_name_pool", [
            "小明", "小红", "小刚", "小丽", "小华", "小芳", "小宇", "小雪",
            "小军", "小婷", "小伟", "小敏", "小龙", "小燕", "阿杰", "阿玲",
            "阿强", "阿珍", "大壮", "小美", "小石头", "小叶子",
        ])
        self._reverse_map: dict[str, str] = {}  # fake → real
        self._name_map: dict[str, str] = {}     # real → fake
        self._name_counts: Counter[str] = Counter()

        # Load explicit mappings
        for real, fake in self._explicit_map.items():
            self._name_map[real] = fake
            self._reverse_map[fake] = real

    # ── public API ──────────────────────────────────────────────────

    def scan_and_build_map(self, directory: str | Path) -> dict[str, str]:
        """Scan all documents, detect names, and build the full anonymization map.

        Returns {real_name: fake_name} (but caller should NOT save this!).
        """
        directory = Path(directory)
        all_text = ""

        # Phase 1: collect all text and do context-based extraction
        candidates: Counter[str] = Counter()
        candidate_contexts: dict[str, list[str]] = {}

        for file_path in sorted(directory.glob("**/*.txt")):
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            all_text += text + "\n"

            # L2: Context-anchored detection (highest confidence)
            for name in self._extract_context_names(text):
                candidates[name] += 3  # Weight: 3x for context match
                if name not in candidate_contexts:
                    candidate_contexts[name] = []
                candidate_contexts[name].append(str(file_path))

        # Phase 2: regex with stoplist filtering (lower confidence)
        for name in self._extract_regex_names(all_text):
            if name not in candidates:
                candidates[name] += 1  # Weight: 1x for regex-only match

        # Phase 3: filter
        # - Must not be in stoplist
        # - Must appear in context OR appear > 2 times
        confirmed: dict[str, int] = {}
        for name, score in candidates.most_common():
            if name in _STOP_WORDS or name in _STOP_2CHAR:
                continue
            if len(name) < 2:
                continue
            # Context-matched names are automatically confirmed
            has_context = name in candidate_contexts
            # Regex-only names need to appear multiple times
            if has_context or score >= 3:
                confirmed[name] = score

        # Phase 4: build name mapping
        for i, (name, _) in enumerate(
            sorted(confirmed.items(), key=lambda x: -x[1])
        ):
            if name in self._name_map:
                continue  # already in explicit mapping
            fake_idx = i % len(self._fake_pool)
            fake = self._fake_pool[fake_idx]
            if i >= len(self._fake_pool):
                cycle = i // len(self._fake_pool)
                fake = f"{fake}{cycle + 1}"
            self._name_map[name] = fake
            self._reverse_map[fake] = name

        self._name_counts = Counter(confirmed)
        return dict(self._name_map)

    def anonymize_text(self, text: str) -> str:
        """Replace all known names in text with their fake equivalents."""
        if not self._name_map:
            return text

        # Sort by length (longest first) to avoid partial replacements
        for real in sorted(self._name_map.keys(), key=len, reverse=True):
            text = text.replace(real, self._name_map[real])
        return text

    def anonymize_file(self, file_path: str | Path, output_path: str | Path | None = None) -> str:
        """Anonymize a file in-place (or to a new path). Returns the anonymized text."""
        path = Path(file_path)
        text = path.read_text(encoding="utf-8", errors="ignore")
        anonymized = self.anonymize_text(text)

        out = Path(output_path) if output_path else path
        out.write_text(anonymized, encoding="utf-8")
        return anonymized

    def anonymize_directory(self, directory: str | Path) -> int:
        """Anonymize all .txt files in a directory in-place. Returns count of files modified."""
        directory = Path(directory)
        count = 0
        for file_path in sorted(directory.glob("**/*.txt")):
            self.anonymize_file(file_path)
            count += 1
        return count

    # ── detection layers ──────────────────────────────────────────

    def _extract_context_names(self, text: str) -> set[str]:
        """L2: Find names that appear next to social interaction words."""
        found: set[str] = set()
        surname_class = f"[{_SURNAMES}]"

        # Pattern: [Name]说/告诉/觉得...
        for verb in _SOCIAL_VERBS:
            pat = re.compile(
                f"({surname_class}[一-鿿]{{1,2}})(?:{verb})"
            )
            for m in pat.finditer(text):
                name = m.group(1)
                if name not in _STOP_WORDS and name not in _STOP_2CHAR:
                    found.add(name)

        # Pattern: 和/跟/找/认识...[Name]
        for prep in _SOCIAL_PREPS:
            pat = re.compile(
                f"(?:{prep})({surname_class}[一-鿿]{{1,2}})"
            )
            for m in pat.finditer(text):
                name = m.group(1)
                if name not in _STOP_WORDS and name not in _STOP_2CHAR:
                    found.add(name)

        # Pattern: [Name]老师/同学/朋友...
        for title in _ROLE_TITLES:
            pat = re.compile(
                f"({surname_class}[一-鿿]{{1,2}})(?:{title})"
            )
            for m in pat.finditer(text):
                name = m.group(1)
                if name not in _STOP_WORDS and name not in _STOP_2CHAR:
                    found.add(name)

        return found

    def _extract_regex_names(self, text: str) -> set[str]:
        """L3/L4: Surname regex with strict stoplist filtering."""
        found: set[str] = set()
        surname_class = f"[{_SURNAMES}]"

        # 3-char names (surname + 2 given chars)
        pat3 = re.compile(f"{surname_class}[一-鿿][一-鿿](?![一-鿿])")
        for m in pat3.finditer(text):
            name = m.group(0)
            if name not in _STOP_WORDS:
                found.add(name)

        # 2-char names (surname + 1 given char) — higher false positive rate
        pat2 = re.compile(f"{surname_class}[一-鿿](?![一-鿿])")
        for m in pat2.finditer(text):
            name = m.group(0)
            if name not in _STOP_2CHAR and name not in _STOP_WORDS:
                found.add(name)

        return found

    # ── stats ────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        return {
            "total_names": len(self._name_map),
            "names": dict(list(self._name_counts.most_common(30))),
        }

    @property
    def mapping_size(self) -> int:
        return len(self._name_map)
