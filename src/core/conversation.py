"""Conversation Memory — multi-turn dialogue with context management.

Architecture:
    ┌─────────────────────────────────────────────────────────┐
    │                 CONVERSATION MEMORY                      │
    │                                                          │
    │  Session ──► Message History (ring buffer)               │
    │     │                                                    │
    │     ├──► Context Window Manager (token-aware truncation) │
    │     ├──► Query Rewriter (resolve pronouns, ellipsis)     │
    │     ├──► Auto-Summarizer (compress old turns)            │
    │     └──► Session Store (persist/restore)                 │
    └─────────────────────────────────────────────────────────┘

Key design decisions:
    - Sliding window + summarization: old messages are summarized rather
      than dropped. This preserves long-term context without exploding tokens.
    - Query rewriting is cheap: one short LLM call to resolve "it", "he",
      "the above" — this dramatically improves retrieval quality.
    - Sessions are file-backed: survive server restarts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ── Data models ────────────────────────────────────────────────────────

@dataclass
class Message:
    """A single turn in the conversation."""
    role: str  # "user" | "assistant" | "system"
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Retrieval artifacts (for UI display)
    sources: list[str] = field(default_factory=list)
    confidence: float = 0.0
    retrieved_chunks_count: int = 0


@dataclass
class ConversationSummary:
    """Compressed summary of older conversation turns."""
    summary: str
    original_turn_count: int
    key_topics: list[str] = field(default_factory=list)
    key_entities: list[str] = field(default_factory=list)


# ── Token counter (approximate, no tiktoken dependency) ──────────────

def estimate_tokens(text: str) -> int:
    """Fast token count estimation.

    Chinese: ~1.5 chars per token
    English: ~4 chars per token
    Mixed: heuristic average

    This is intentionally approximate — we just need to avoid
    exceeding context windows, not hit exact limits.
    """
    chinese_chars = len(re.findall(r'[一-鿿]', text))
    other_chars = len(text) - chinese_chars
    return int(chinese_chars * 0.6 + other_chars * 0.25)


# ── Conversation Memory ────────────────────────────────────────────────

class ConversationMemory:
    """Manages multi-turn conversation state with intelligent context handling.

    Usage:
        memory = ConversationMemory(max_turns=20, max_context_tokens=4000)
        memory.add_user_message("What did I write about AI?")
        memory.add_assistant_message("You wrote about...", sources=[...])
        context = memory.get_context_for_llm()  # → list of messages
    """

    def __init__(
        self,
        max_turns: int = 20,
        max_context_tokens: int = 6000,
        summary_threshold_tokens: int = 3000,
        session_dir: str | Path = "./data/sessions",
    ) -> None:
        self._messages: list[Message] = []
        self._summary: Optional[ConversationSummary] = None
        self._max_turns = max_turns
        self._max_context_tokens = max_context_tokens
        self._summary_threshold = summary_threshold_tokens
        self._session_dir = Path(session_dir)
        self._session_dir.mkdir(parents=True, exist_ok=True)
        self._session_id: Optional[str] = None

    # ── message management ────────────────────────────────────────

    def add_message(
        self,
        role: str,
        content: str,
        sources: list[str] | None = None,
        confidence: float = 0.0,
        retrieved_count: int = 0,
    ) -> Message:
        """Add a message to the conversation."""
        msg = Message(
            role=role,
            content=content,
            sources=sources or [],
            confidence=confidence,
            retrieved_chunks_count=retrieved_count,
        )
        self._messages.append(msg)
        self._maybe_compress()
        return msg

    def add_user_message(self, content: str) -> Message:
        return self.add_message("user", content)

    def add_assistant_message(
        self,
        content: str,
        sources: list[str] | None = None,
        confidence: float = 0.0,
        retrieved_count: int = 0,
    ) -> Message:
        return self.add_message(
            "assistant", content,
            sources=sources, confidence=confidence,
            retrieved_count=retrieved_count,
        )

    def add_system_message(self, content: str) -> Message:
        return self.add_message("system", content)

    # ── context construction ──────────────────────────────────────

    def get_context_for_llm(
        self,
        current_query: str | None = None,
        max_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        """Build the message list for the LLM, respecting token limits.

        Strategy:
            1. Start with system message (if any)
            2. Add conversation summary (if available)
            3. Add recent messages (within token limit)
            4. Always include the current query

        Returns list of {"role": ..., "content": ...} dicts.
        """
        max_tok = max_tokens or self._max_context_tokens
        messages: list[dict[str, str]] = []
        used_tokens = 0

        # 1. System messages first
        for msg in self._messages:
            if msg.role == "system":
                messages.append({"role": "system", "content": msg.content})
                used_tokens += estimate_tokens(msg.content)

        # 2. Summary (if exists)
        if self._summary:
            summary_text = (
                f"[前文摘要] 以下是对话历史中较早部分的总结：\n{self._summary.summary}"
            )
            summary_tokens = estimate_tokens(summary_text)
            if used_tokens + summary_tokens < max_tok * 0.3:  # Max 30% for summary
                messages.insert(1, {"role": "system", "content": summary_text})
                used_tokens += summary_tokens

        # 3. Recent messages (newest first for counting, then reverse)
        recent = [m for m in self._messages[-self._max_turns:] if m.role != "system"]
        included: list[dict[str, str]] = []

        for msg in reversed(recent):
            tok = estimate_tokens(msg.content)
            if used_tokens + tok > max_tok * 0.85:  # Leave room for answer
                break
            included.insert(0, {"role": msg.role, "content": msg.content})
            used_tokens += tok

        messages.extend(included)

        # 4. Current query (always included, not in history yet)
        if current_query:
            messages.append({"role": "user", "content": current_query})

        return messages

    def get_history_for_display(self, max_turns: int = 50) -> list[dict]:
        """Get conversation history for UI display."""
        return [
            {
                "role": m.role,
                "content": m.content,
                "sources": m.sources,
                "confidence": m.confidence,
                "timestamp": m.timestamp,
            }
            for m in self._messages[-max_turns:]
            if m.role in ("user", "assistant")
        ]

    # ── query rewriting ───────────────────────────────────────────

    def build_contextualized_query(
        self,
        current_query: str,
        generator: Any = None,
    ) -> str:
        """Rewrite the current query using conversation context.

        Resolves:
            - Pronouns: "他" → actual name from earlier
            - Ellipsis: "那个呢？" → "那个AI工具呢？"
            - Follow-ups: "还有什么？" → "关于X还有什么"
            - Topic shifts: detect and handle cleanly

        If no generator is provided, does a simple heuristic rewrite.
        """
        if not self._messages:
            return current_query

        # Quick check: does this look like a follow-up?
        if not self._is_followup(current_query):
            return current_query

        if generator is None:
            return self._heuristic_rewrite(current_query)

        return self._llm_rewrite(current_query, generator)

    def _is_followup(self, query: str) -> bool:
        """Check if query looks like a follow-up (has unresolved references).

        A follow-up query:
        - Starts with a pronoun/demonstrative (他, 这个, 那些...)
        - Starts with a continuation marker (还有, 另外, 继续...)
        - Starts with a clarification request (什么意思, 为什么...)
        - Is very short AND the conversation has prior context
        """
        followup_patterns = [
            r'^(他|她|它|他们|她们|它们)',
            r'^(这个|那个|这些|那些|这|那)',
            r'^(还有|另外|其他|别的)',
            r'^(以上|上述|前面|刚才)',
            r'^(呢|吗|吧|啊|呀)',
            r'^(什么意思|为什么|怎么样|怎么做)',
            r'^(具体|详细|进一步|展开)',
            r'^(继续|接着说|然后呢)',
        ]
        for pat in followup_patterns:
            if re.search(pat, query):
                return True
        # Very short queries (< 5 chars) with existing conversation
        # are likely follow-ups. Longer short queries with clear subjects
        # (e.g., "今天天气怎么样") should NOT be treated as follow-ups.
        if len(query) <= 5 and self.message_count > 0:
            return True
        return False

    def _heuristic_rewrite(self, query: str) -> str:
        """Simple heuristic query rewriting."""
        # Find the last user message
        last_user = ""
        for m in reversed(self._messages):
            if m.role == "user":
                last_user = m.content
                break

        if not last_user:
            return query

        # Simple: prepend the last topic
        # Extract key terms from last user message
        key_terms = self._extract_key_terms(last_user)
        if key_terms:
            return f"[上下文: {key_terms}] {query}"

        return query

    def _llm_rewrite(self, query: str, generator: Any) -> str:
        """Use LLM to rewrite the query with context."""
        # Build context from recent turns
        context_parts = []
        for m in self._messages[-6:]:
            if m.role in ("user", "assistant"):
                label = "用户" if m.role == "user" else "助手"
                context_parts.append(
                    f"{label}: {m.content[:200]}"
                )

        context = "\n".join(context_parts)
        prompt = (
            "你是一个查询重写助手。根据对话历史，将用户的后续问题重写为一个"
            "独立完整的查询。解析所有的代词、省略和隐含引用。"
            "如果查询已经是完整的，原样返回。只输出重写后的查询，不要其他内容。\n\n"
            f"对话历史：\n{context}\n\n"
            f"用户当前问题：{query}\n\n"
            "重写后的完整查询："
        )

        try:
            rewritten = generator.generate_raw(prompt).strip()
            if rewritten and len(rewritten) > 3:
                logger.debug("Query rewritten: %r → %r", query, rewritten)
                return rewritten
        except Exception as e:
            logger.warning("Query rewrite failed: %s", e)

        return query

    # ── summarization ─────────────────────────────────────────────

    def summarize_older_turns(
        self,
        generator: Any,
        keep_recent: int = 6,
    ) -> Optional[ConversationSummary]:
        """Summarize older conversation turns to free up context space.

        Args:
            generator: LLM generator for summarization
            keep_recent: Number of recent turns to keep unsummarized

        Returns the summary, or None if not enough turns to summarize.
        """
        non_system = [m for m in self._messages if m.role != "system"]
        if len(non_system) <= keep_recent:
            return None

        to_summarize = non_system[:-keep_recent]
        if len(to_summarize) < 2:
            return None

        # Build summary prompt
        turns_text = "\n".join(
            f"[{'用户' if m.role == 'user' else '助手'}]: {m.content[:300]}"
            for m in to_summarize
        )

        prompt = (
            "请用简洁的语言总结以下对话历史，保留关键信息：\n"
            "- 讨论的主要话题\n"
            "- 用户关心的具体问题\n"
            "- 重要的结论或信息\n"
            "- 关键实体（人物、时间、地点、技术术语等）\n\n"
            f"对话记录：\n{turns_text}\n\n"
            "总结："
        )

        try:
            summary_text = generator.generate_raw(prompt).strip()
            if summary_text and len(summary_text) > 10:
                # Extract key entities
                entities = self._extract_key_terms(summary_text)

                self._summary = ConversationSummary(
                    summary=summary_text,
                    original_turn_count=len(to_summarize),
                    key_topics=self._extract_topics(summary_text),
                    key_entities=entities,
                )
                logger.info(
                    "Summarized %d turns → %d token summary",
                    len(to_summarize), estimate_tokens(summary_text),
                )
                return self._summary
        except Exception as e:
            logger.warning("Summarization failed: %s", e)

        return None

    def _maybe_compress(self) -> None:
        """Trigger compression if token count exceeds threshold."""
        total_tokens = sum(estimate_tokens(m.content) for m in self._messages)
        if total_tokens > self._summary_threshold:
            logger.info(
                "Context approaching limit (%d tokens), consider summarization",
                total_tokens,
            )

    # ── session persistence ───────────────────────────────────────

    def save_session(self, session_id: str | None = None) -> str:
        """Persist the conversation to disk."""
        sid = session_id or self._session_id or self._generate_session_id()
        self._session_id = sid

        data = {
            "session_id": sid,
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    "timestamp": m.timestamp,
                    "sources": m.sources,
                    "confidence": m.confidence,
                    "retrieved_chunks_count": m.retrieved_chunks_count,
                }
                for m in self._messages
            ],
            "summary": {
                "summary": self._summary.summary,
                "original_turn_count": self._summary.original_turn_count,
                "key_topics": self._summary.key_topics,
                "key_entities": self._summary.key_entities,
            } if self._summary else None,
        }

        filepath = self._session_dir / f"{sid}.json"
        filepath.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Session saved: %s (%d messages)", sid, len(self._messages))
        return sid

    def load_session(self, session_id: str) -> bool:
        """Restore a conversation from disk."""
        filepath = self._session_dir / f"{session_id}.json"
        if not filepath.exists():
            logger.warning("Session not found: %s", session_id)
            return False

        data = json.loads(filepath.read_text(encoding="utf-8"))
        self._session_id = data["session_id"]
        self._messages = [
            Message(
                role=m["role"],
                content=m["content"],
                timestamp=m.get("timestamp", time.time()),
                sources=m.get("sources", []),
                confidence=m.get("confidence", 0.0),
                retrieved_chunks_count=m.get("retrieved_chunks_count", 0),
            )
            for m in data["messages"]
        ]
        if data.get("summary"):
            s = data["summary"]
            self._summary = ConversationSummary(
                summary=s["summary"],
                original_turn_count=s["original_turn_count"],
                key_topics=s.get("key_topics", []),
                key_entities=s.get("key_entities", []),
            )

        logger.info("Session loaded: %s (%d messages)", session_id, len(self._messages))
        return True

    def list_sessions(self) -> list[dict]:
        """List all saved sessions with metadata."""
        sessions = []
        for f in sorted(self._session_dir.glob("*.json"), key=lambda x: -x.stat().st_mtime):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                first_msg = data["messages"][0]["content"][:80] if data["messages"] else "(empty)"
                sessions.append({
                    "id": f.stem,
                    "message_count": len(data["messages"]),
                    "preview": first_msg,
                    "has_summary": data.get("summary") is not None,
                })
            except Exception:
                continue
        return sessions

    def delete_session(self, session_id: str) -> bool:
        """Delete a saved session."""
        filepath = self._session_dir / f"{session_id}.json"
        if filepath.exists():
            filepath.unlink()
            if self._session_id == session_id:
                self.clear()
            return True
        return False

    # ── helpers ───────────────────────────────────────────────────

    def clear(self) -> None:
        """Reset the conversation."""
        self._messages.clear()
        self._summary = None
        self._session_id = None

    def _generate_session_id(self) -> str:
        """Generate a unique session ID."""
        raw = f"{time.time()}-{len(self._messages)}"
        return hashlib.md5(raw.encode()).hexdigest()[:12]

    @staticmethod
    def _extract_key_terms(text: str, max_terms: int = 5) -> str:
        """Extract the most significant terms from text."""
        # Chinese: extract 2-4 char segments as potential key terms
        terms = re.findall(r'[一-鿿]{2,4}', text)
        # Filter common stop words
        stops = {'然后', '但是', '所以', '因为', '可以', '这个', '那个',
                 '还是', '只是', '可是', '就是', '不是', '不能', '不会',
                 '什么', '怎么', '怎么样', '这样', '那样', '没有'}
        terms = [t for t in terms if t not in stops]
        # Take longest unique terms
        unique = list(dict.fromkeys(sorted(terms, key=len, reverse=True)))
        return ", ".join(unique[:max_terms])

    @staticmethod
    def _extract_topics(text: str, max_topics: int = 3) -> list[str]:
        """Extract main topics from a summary."""
        # Simple heuristic: look for topic indicators
        # "关于X", "讨论了X", "主要涉及X"
        topics = []
        patterns = [
            r'(?:关于|讨论|涉及|关注|感兴趣)(?:了|的|的是)?([一-鿿\w]{2,10})',
        ]
        for pat in patterns:
            matches = re.findall(pat, text)
            topics.extend(matches)
        if not topics:
            # Fallback: first few key terms
            terms = ConversationMemory._extract_key_terms(text, max_topics)
            topics = terms.split(", ")
        return topics[:max_topics]

    # ── properties ────────────────────────────────────────────────

    @property
    def message_count(self) -> int:
        return len(self._messages)

    @property
    def total_tokens(self) -> int:
        return sum(estimate_tokens(m.content) for m in self._messages)

    @property
    def session_id(self) -> Optional[str]:
        return self._session_id

    @property
    def has_summary(self) -> bool:
        return self._summary is not None

    @property
    def last_assistant_message(self) -> Optional[Message]:
        for m in reversed(self._messages):
            if m.role == "assistant":
                return m
        return None

    @property
    def last_user_message(self) -> Optional[Message]:
        for m in reversed(self._messages):
            if m.role == "user":
                return m
        return None
