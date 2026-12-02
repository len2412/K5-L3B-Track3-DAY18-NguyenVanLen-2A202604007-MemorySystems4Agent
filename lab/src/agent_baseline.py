from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from vi_text import split_sentences


_RECALL_REQUEST = re.compile(r"\b(?:nhắc lại|nhớ (?:được )?gì|tóm tắt|(?:mình|tôi|tớ|em) là ai)\b")
_QUESTION = re.compile(r"\?|\b(?:gì(?! đó)|ở đâu|thế nào|phải không|đúng không)\b")
_RECALL_FIELDS = {
    "name": r"tên|gọi (?:mình|tôi|tớ|em) là gì",
    "location": r"nơi ở|chỗ ở|địa chỉ|(?:ở|sống|cư trú) (?:ở )?đâu|(?:đang|còn) ở|(?:sống|cư trú) (?:ở|tại)",
    "profession": r"nghề(?: nghiệp)?|công việc|làm (?:việc )?gì|vai trò",
    "response_style": r"style|(?:kiểu|cách|phong cách) (?:trả lời|giải thích)|trả lời (?:như )?thế nào",
    "interests": r"(?:mối )?quan tâm|sở thích|thích (?:những )?gì",
    "favorite_drink": r"(?:đồ|thức) uống|uống gì",
    "favorite_food": r"món ăn|ăn gì",
    "pet": r"thú cưng|vật nuôi|nuôi",
}


def _recall_response(message: str, facts: dict[str, str]) -> str | None:
    sentences = (sentence.casefold() for sentence in split_sentences(message))
    request = " ".join(sentence for sentence in sentences if _QUESTION.search(sentence) or _RECALL_REQUEST.search(sentence))
    fields = [key for key, pattern in _RECALL_FIELDS.items() if re.search(rf"\b(?:{pattern})\b", request)]
    if not fields:
        if not _RECALL_REQUEST.search(request):
            return None
        fields = list(PROFILE_FIELDS)
    recalled = [f"{PROFILE_FIELDS[key]}: {facts[key]}" for key in fields if key in facts]
    return ". ".join(recalled) + "." if recalled else "Mình chưa có thông tin đó trong cuộc trò chuyện này."


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0
    facts: dict[str, str] = field(default_factory=dict)


class BaselineAgent:
    """An offline agent with in-memory history scoped to each thread ID."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return a deterministic reply using the history of the supplied thread."""

        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        user_tokens = estimate_tokens(message)
        # Before adding the reply, token_usage is the size of the prior transcript.
        prompt_tokens = session.token_usage + user_tokens
        updates = extract_profile_updates(message)
        session.facts.update(updates)
        response = _recall_response(message, session.facts)
        if response is None:
            response = "Mình đã ghi nhận thông tin bạn vừa chia sẻ."

        session.messages.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": response},
        ])
        session.token_usage += user_tokens + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
