from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict, cast

from vi_text import find_known_locations, split_sentences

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
    """Estimate one token per four non-padding characters, rounded up."""
    return (len(text.strip()) + 3) // 4


@dataclass
class UserProfileStore:
    """Persistent UTF-8 Markdown storage, isolated by user ID."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        folder = "user-" + user_id.encode("utf-8").hex()
        path = self.root_dir / folder / "User.md"
        if not path.resolve().is_relative_to(self.root_dir.resolve()):
            raise ValueError("Profile path escapes its root directory")
        return path

    def read_text(self, user_id: str) -> str:
        try:
            return self.path_for(user_id).read_bytes().decode("utf-8")
        except FileNotFoundError:
            return ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = NamedTemporaryFile(dir=path.parent, delete=False)
        temporary_path = Path(temporary.name)
        try:
            with temporary:
                temporary.write(content.encode("utf-8"))
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        edited = content.replace(search_text, replacement, 1)
        if edited == content:
            return False
        self.write_text(user_id, edited)
        return True

    def file_size(self, user_id: str) -> int:
        try:
            return self.path_for(user_id).stat().st_size
        except FileNotFoundError:
            return 0


_SELF = r"(?:mình|tôi|em|tớ)"
_FACT_PREFIX = rf"(?:(?:{_SELF}|bây giờ|giờ|hiện tại|hiện|đang|vẫn|đã)\s+)*"
_FACT_PATTERNS = {
    "name": rf"(?:{_SELF}\s+tên\s+(?:là\s+)?|tên\s+(?:của\s+)?{_SELF}\s+là\s+)",
    "location": _FACT_PREFIX + r"(?:chuyển (?:sang |đến |về ))?(?:sống ở|ở)\s+",
    "profession": (
        rf"(?:{_FACT_PREFIX}(?:làm(?: nghề)?|chuyển sang(?: làm)?)\s+"
        rf"(?!(?:bài|việc|dự án|đồ án|thêm|thử)\b)"
        rf"|nghề(?: nghiệp)?\s+(?:của\s+)?{_SELF}\s+(?:vẫn\s+)?là\s+)"
    ),
    "response_style": (
        rf"(?:{_SELF}\s+(?:muốn bạn|thích (?:cách|kiểu))\s+|hãy\s+)"
        r"(?:trả lời|giải thích)\s+"
    ),
    "interests": _FACT_PREFIX + r"(?:quan tâm(?: nhiều)? (?:đến|tới)|thích|học thêm về)\s+",
    "favorite_drink": rf"đồ uống yêu thích(?:\s+của\s+{_SELF})?\s+là\s+",
    "favorite_food": rf"món ăn yêu thích(?:\s+của\s+{_SELF})?\s+là\s+",
    "pet": rf"(?:{_SELF}\s+(?:đang\s+)?nuôi|thú cưng(?:\s+của\s+{_SELF})?\s+là)\s+",
}
_CLAUSE_BOUNDARY = re.compile(
    rf"[;:]\s*|(?:,\s*|\s+(?:và|nhưng|chứ|mà)\s+)"
    rf"(?={_SELF}\s|(?:bây giờ|giờ|hiện|đang|vẫn|đã|không còn|sống ở|làm|hãy)\s"
    rf"|(?:tên|nghề(?: nghiệp)?)\s+(?:của\s+)?{_SELF}\s)",
    re.IGNORECASE,
)
_QUESTION_WORDS = re.compile(
    r"\b(?:gì|ở đâu|như thế nào|phải không|đúng không|hay không)\b", re.IGNORECASE
)
_UNSTABLE = re.compile(
    r"\b(?:chỉ là|câu đùa|giả sử|có thể sẽ|đi (?:họp|công tác|du lịch)|"
    r"công tác|tạm thời|vài ngày|làm việc|không còn|không (?:ở|sống|làm))\b",
    re.IGNORECASE,
)


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract stable facts from explicit statements, in conversation order."""
    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if sentence.endswith("?"):
            continue
        sentence = sentence.rstrip(".!")
        if re.search(r"\b(?:giả sử|nếu)\b", sentence, re.IGNORECASE) and not re.search(
            r"\bhãy (?:trả lời|giải thích)\b", sentence, re.IGNORECASE
        ):
            continue
        for clause in _CLAUSE_BOUNDARY.split(sentence):
            clause = clause.strip(" ,")
            if _UNSTABLE.search(clause) or _QUESTION_WORDS.search(clause):
                continue
            for key, prefix in _FACT_PATTERNS.items():
                match = re.fullmatch(prefix + r"(.+)", clause, re.IGNORECASE)
                if match:
                    value = match[1].strip(" ,.!;")
                    if key == "location":
                        locations = find_known_locations(value)
                        if locations:
                            value = locations[0][0]
                    if value:
                        updates[key] = value
                    break
    return updates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Summarize older messages as stable facts and short context excerpts."""
    return _summarize(messages, max_items)


def _short_excerpt(text: str) -> str:
    text = " ".join(text.split())
    return text[:77].rstrip() + "..." if len(text) > 80 else text


def _summarize(
    messages: list[dict[str, str]], max_items: int = 6, previous: str = ""
) -> str:
    facts: dict[str, str] = {}
    notes: list[str] = []
    for line in previous.splitlines():
        key, separator, value = line.partition(": ")
        if separator and key in PROFILE_FIELDS:
            facts[key] = value
        elif line.startswith("- "):
            notes.append(line[2:])

    for message in messages:
        content = message["content"].strip()
        updates = extract_profile_updates(content) if message["role"] == "user" else {}
        if updates:
            facts.update({key: _short_excerpt(value) for key, value in updates.items()})
        elif content:
            notes.append(_short_excerpt(content))

    # Keep stable facts ahead of excerpts when the item limit is reached.
    if max_items <= 0:
        return ""
    lines = [f"{key}: {value}" for key, value in facts.items()]
    remaining = max_items - len(lines)
    if remaining > 0:
        recent_notes = list(dict.fromkeys(reversed(notes)))[:remaining]
        lines.extend(f"- {note}" for note in reversed(recent_notes))
    return "\n".join(lines[:max_items])


class _ThreadContext(TypedDict):
    messages: list[dict[str, str]]
    summary: str
    compactions: int


@dataclass
class CompactMemoryManager:
    """Bounded summaries and recent messages for independent threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        context = cast(_ThreadContext, self.state.setdefault(thread_id, self.context(thread_id)))
        messages = context["messages"]
        messages.append({"role": role, "content": content})

        older_count = len(messages) - max(0, self.keep_messages)
        if older_count <= 0:
            return
        tokens = estimate_tokens(context["summary"]) + sum(
            estimate_tokens(message["content"]) for message in messages
        )
        if tokens <= self.threshold_tokens:
            return

        context["summary"] = _summarize(
            messages[:older_count], len(PROFILE_FIELDS) + 2, context["summary"]
        )
        del messages[:older_count]
        context["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        return self.state.get(thread_id, {"messages": [], "summary": "", "compactions": 0})

    def compaction_count(self, thread_id: str) -> int:
        return cast(int, self.context(thread_id)["compactions"])
