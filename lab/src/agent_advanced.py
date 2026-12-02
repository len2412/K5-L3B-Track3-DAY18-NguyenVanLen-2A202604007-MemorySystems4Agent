from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, cast
from unicodedata import normalize

from agent_baseline import _recall_response
from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)


_FIELD_KEYS = {key: key for key in PROFILE_FIELDS} | {
    label.casefold(): key for key, label in PROFILE_FIELDS.items()
}
_QUESTION_VALUE = re.compile(r"\?|\b(?:gì|nào|đâu|à|ư)(?:[.!\s]*$|\s+vậy\b)", re.IGNORECASE)
_REQUEST_PARAPHRASES = (
    (re.compile(r"\b(?:hãy|xin|vui lòng) nhắc(?! lại\b)", re.IGNORECASE), "nhắc lại"),
    (
        re.compile(r"\b(?:nơi|chỗ) (?:mình|tôi|tớ|em) (?:(?:hiện|đang) )?(?:sống|cư trú|ở)\b", re.IGNORECASE),
        "nơi ở",
    ),
)


def _profile_updates(message: str) -> dict[str, str]:
    # A request without a question mark can still produce an interrogative value.
    return {
        key: value for key, value in extract_profile_updates(message).items()
        if not _QUESTION_VALUE.search(value)
    }


def _fact_line(line: str) -> tuple[str | None, str]:
    label, _, value = line.strip().removeprefix("- ").partition(":")
    return _FIELD_KEYS.get(label.strip(" *").casefold()), value.strip()


def _read_facts(text: str) -> dict[str, str]:
    facts = {}
    for line in text.splitlines():
        key, value = _fact_line(line)
        if key and value and not _QUESTION_VALUE.search(value):
            facts[key] = value
    return facts


def _update_profile(profile: str, updates: dict[str, str]) -> str:
    existing = _read_facts(profile)
    changed = {key: value for key, value in updates.items() if existing.get(key) != value}
    if not changed:
        return profile

    # Remove stale entries while preserving free-form Markdown and unrelated fields.
    lines = [line for line in profile.splitlines(keepends=True) if _fact_line(line)[0] not in changed]
    body = "".join(lines).rstrip("\r\n") or "# User"
    newline = "\r\n" if "\r\n" in profile else "\n"
    return newline.join([body, *(f"- {key}: {value}" for key, value in changed.items()), ""])


def _thread_key(user_id: str, thread_id: str) -> str:
    return f"{len(user_id)}:{user_id}:{thread_id}"


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """An offline agent with persistent profiles and compact per-thread history."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._compact_keys: dict[str, set[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return a deterministic reply using the user's profile and thread context."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._compact_keys.get(thread_id, ()))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = _profile_updates(message)
        if updates:
            profile = self.profile_store.read_text(user_id)
            updated = _update_profile(profile, updates)
            if updated != profile:
                self.profile_store.write_text(user_id, updated)

        key = _thread_key(user_id, thread_id)
        user_tokens = estimate_tokens(message)
        keep_current = self.compact_memory.keep_messages > 0
        if keep_current:
            self.compact_memory.append(key, "user", message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        if not keep_current:
            # Count the full current message before a zero-retention thread compacts it.
            prompt_tokens += user_tokens
        response = self._offline_response(user_id, thread_id, message)

        if not keep_current:
            self.compact_memory.append(key, "user", message)
        self.compact_memory.append(key, "assistant", response)
        self._compact_keys.setdefault(thread_id, set()).add(key)
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + user_tokens + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(_thread_key(user_id, thread_id))
        profile_tokens = estimate_tokens(self.profile_store.read_text(user_id))
        summary_tokens = estimate_tokens(cast(str, context["summary"]))
        recent = cast(list[dict[str, str]], context["messages"])
        return profile_tokens + summary_tokens + sum(estimate_tokens(item["content"]) for item in recent)

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        context = self.compact_memory.context(_thread_key(user_id, thread_id))
        facts = _read_facts(cast(str, context["summary"]))
        recent = cast(list[dict[str, str]], context["messages"])
        for item in recent:
            if item["role"] == "user":
                facts.update(_profile_updates(item["content"]))

        # The profile holds corrections made in any of the user's threads.
        facts.update(_read_facts(self.profile_store.read_text(user_id)))
        if "response_style" in facts:
            # Use the standard phrasing for a preference to keep replies brief.
            facts["response_style"] = re.sub(r"\bngắn\b(?! gọn\b)", "ngắn gọn", facts["response_style"])
        request = normalize("NFC", message)
        for pattern, replacement in _REQUEST_PARAPHRASES:
            request = pattern.sub(replacement, request)
        response = _recall_response(request, facts)
        return response if response is not None else "Mình đã ghi nhận thông tin bạn vừa chia sẻ."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
