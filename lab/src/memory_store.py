from __future__ import annotations

import re
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict

from vi_text import normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """Approximate one token per four characters, rounded up."""

    return (len(text.strip()) + 3) // 4


@dataclass
class UserProfileStore:
    """Persistent storage for one UTF-8 `User.md` per user."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        # A fixed-length ASCII key avoids path separators and case-folding on Windows.
        directory = sha256(user_id.encode("utf-8")).hexdigest()
        path = self.root_dir / directory / "User.md"
        expected_path = self.root_dir.resolve() / directory / "User.md"
        if path.resolve() != expected_path:
            raise ValueError("Profile path is redirected by a symbolic link")
        return path

    def read_text(self, user_id: str) -> str:
        try:
            with self.path_for(user_id).open(encoding="utf-8", newline="") as profile:
                return profile.read()
        except FileNotFoundError:
            return ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
            ) as profile:
                pending = Path(profile.name)
                profile.write(content)
            pending.replace(path)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        original = self.read_text(user_id)
        if not search_text:
            return False
        updated = original.replace(search_text, replacement, 1)
        if updated == original:
            return False
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        try:
            return self.path_for(user_id).stat().st_size
        except FileNotFoundError:
            return 0


_PERSON = r"(?:mình|tôi|tớ|em)"
_TIME = r"(?:hiện tại|hiện giờ|hiện|bây giờ|giờ|đang|vẫn|mới)"
_CURRENT = rf"(?:{_TIME}\s+)*"
_SUBJECT = rf"{_CURRENT}(?:{_PERSON}\s+{_CURRENT})?"
_IS = r"(?:thì\s+)?(?:vẫn\s+)?(?:là|:)\s*"
_FACT_PREFIXES = {
    "name": rf"(?:{_PERSON} tên(?: là)? |tên(?: của)? {_PERSON}\s*{_IS})",
    "location": (
        rf"(?:nơi ở(?: hiện tại)?(?: của {_PERSON})?\s*{_IS}|"
        rf"{_SUBJECT}(?:(?:chuyển sang )?(?:sống|sinh sống|cư trú) (?:ở|tại) |(?:chuyển|dọn) (?:về|đến) )|"
        rf"(?:{_CURRENT}{_PERSON} |{_TIME} ){_CURRENT}ở )"
    ),
    "profession": (
        rf"(?:(?:nghề(?: nghiệp)?|công việc)(?: hiện tại)?(?: của {_PERSON})?\s*{_IS}|"
        rf"{_SUBJECT}(?:chuyển sang )?làm (?:việc (?:với vai trò |là )|nghề )?(?!việc\b))"
    ),
    "response_style": (
        rf"(?:{_PERSON} {_CURRENT}muốn (?:bạn )?(?:câu |style )?trả lời |"
        rf"{_PERSON} (?:thích|ưu tiên) (?:cách |kiểu |câu )?trả lời |(?:hãy|nên) trả lời |"
        rf"(?:style|cách|phong cách) trả lời(?: mong muốn)?\s*{_IS})"
    ),
    "interests": rf"{_PERSON} {_CURRENT}(?:quan tâm (?:nhiều )?(?:đến |tới |về )?|thích )",
    "favorite_drink": rf"(?:đồ uống|thức uống) yêu thích(?: của {_PERSON})?\s*{_IS}",
    "favorite_food": rf"món ăn yêu thích(?: của {_PERSON})?\s*{_IS}",
    "pet": rf"(?:{_PERSON} {_CURRENT}nuôi |thú cưng(?: của {_PERSON})?\s*{_IS})",
}
_FACT_PATTERN = re.compile(
    "|".join(rf"(?P<{key}>{prefix})" for key, prefix in _FACT_PREFIXES.items()), re.IGNORECASE
)
_JOKE = rf"(?:{_PERSON}|đó)?\s*(?:chỉ\s+)?(?:(?:nói\s+)?đùa(?:\s+thôi)?|là câu đùa)[.!\s]*$"
_CLAUSE_BREAK = re.compile(
    rf";\s*|(?:[:,]\s*|\s+(?:và|nhưng|mà)\s+)(?=(?:{_PERSON}|{_TIME}|"
    r"làm|chuyển|dọn|sống|nghề|công việc|nơi ở|hãy)\b)",
    re.IGNORECASE,
)
_NON_FACT = re.compile(
    r"\b(?:câu đùa|đùa thôi|nói đùa|giả sử|ví dụ như|đi (?:họp|du lịch|công tác)|"
    r"phải không|đúng không|hay không|tên gì|ở đâu|nghề gì|là gì|như thế nào)\b",
    re.IGNORECASE,
)
_VALUE_END = re.compile(
    r"(?:,\s*|\s+)(?:chứ không|dù trước|không đổi|chưa chuyển|để|vì|"
    r"cho (?:một|công ty|nhóm|startup)|như (?:cũ|trước))\b",
    re.IGNORECASE,
)
_PREVIOUS_FACT = re.compile(
    rf"{_SUBJECT}không còn (?:(?P<profession>làm)|(?P<location>(?:sống )?ở))\b",
    re.IGNORECASE,
)
_CHANGE = re.compile(rf"{_SUBJECT}chuyển sang\s+", re.IGNORECASE)
_UNSTABLE_STARTS = {
    "profession": ("bài ", "ca ", "dự án ", "một bài ", "ở ", "tại "),
    "interests": ("chuyện này", "điều này", "kiểu này", "tin này", "tin đó"),
    "response_style": ("còn ",),
}
_CONTEXTUAL_INTEREST = re.compile(r"^(?:tin|kiểu|ví dụ)\b[^,]{0,32}\b(?:này|đó)$", re.IGNORECASE)


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract explicit Vietnamese profile statements, keeping the last value for each field."""

    updates: dict[str, str] = {}
    # Treat a standalone disavowal immediately after a claim as part of that claim.
    sentences = split_sentences(message)
    for sentence, following in zip(sentences, sentences[1:] + [""]):
        if "?" in sentence or sentence.casefold().startswith(("nếu ", "giả sử ")):
            continue
        if re.fullmatch(_JOKE, following, flags=re.IGNORECASE):
            continue
        sentence = re.sub(r"^(?:chào bạn|à|bạn nhớ là),?\s+", "", sentence, flags=re.IGNORECASE)
        previous_field = None
        clauses = _CLAUSE_BREAK.split(sentence)
        for clause, next_clause in zip(clauses, clauses[1:] + [""]):
            previous = _PREVIOUS_FACT.match(clause)
            if previous:
                previous_field = previous.lastgroup
                continue
            if _NON_FACT.search(clause) or re.fullmatch(_JOKE, next_clause, flags=re.IGNORECASE):
                continue
            match = _FACT_PATTERN.match(clause)
            change = _CHANGE.match(clause) if previous_field and not match else None
            if match:
                field = match.lastgroup
                value = clause[match.end():]
            elif change:
                field = previous_field
                value = clause[change.end():]
            else:
                continue
            value = _VALUE_END.split(value, maxsplit=1)[0].strip(" .!,;:")
            excluded = ("không ", "chưa ", "sẽ ") + _UNSTABLE_STARTS.get(field, ())
            if not field or not value or value.casefold().startswith(excluded):
                continue
            if field == "interests" and _CONTEXTUAL_INTEREST.match(value):
                continue
            updates[field] = value
    return updates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Retain stable facts and up to `max_items` short excerpts from older messages."""

    return _extend_summary("", messages, max_items)


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


def _extend_summary(previous: str, messages: list[dict[str, str]], max_items: int = 6) -> str:
    facts: dict[str, str] = {}
    excerpts: dict[str, None] = {}
    for line in previous.splitlines():
        key, _, value = line.partition(": ")
        if key in PROFILE_FIELDS:
            facts[key] = value
        elif line.startswith("- "):
            excerpts[line[2:]] = None

    for message in messages:
        content = normalize_text(message["content"])
        if not content:
            continue
        updates = extract_profile_updates(message["content"]) if message["role"] == "user" else {}
        if updates:
            facts.update(updates)
        else:
            excerpt = f"{message['role']}: {_shorten(content, 120)}"
            excerpts.pop(excerpt, None)
            excerpts[excerpt] = None

    lines = [f"{key}: {_shorten(value, 160)}" for key, value in facts.items()]
    if max_items > 0:
        lines.extend(f"- {excerpt}" for excerpt in list(excerpts)[-max_items:])
    return "\n".join(lines)


class _ThreadContext(TypedDict):
    messages: list[dict[str, str]]
    summary: str
    compactions: int


@dataclass
class CompactMemoryManager:
    """Compact older history independently for each thread."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, _ThreadContext] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        messages = thread["messages"]
        messages.append({"role": role, "content": content})
        older_count = len(messages) - max(0, self.keep_messages)
        if older_count <= 0:
            return
        tokens = estimate_tokens(thread["summary"]) + sum(estimate_tokens(item["content"]) for item in messages)
        if tokens > self.threshold_tokens:
            thread["summary"] = _extend_summary(thread["summary"], messages[:older_count])
            thread["messages"] = messages[older_count:]
            thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [message.copy() for message in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return thread["compactions"] if thread is not None else 0
