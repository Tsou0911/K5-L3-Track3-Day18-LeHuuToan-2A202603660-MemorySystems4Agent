from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model


_PROFILE_LINE = re.compile(r"^([a-z_]+):\s*(.*)$")


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Offline agent with thread, persistent profile, and compact memory layers.

    The optional live provider integration is deliberately separate from the
    deterministic core used by the required benchmark.
    """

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

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return a response and update the token counters for this thread."""
        if not self.force_offline and self.langchain_agent is not None:
            result = self.langchain_agent.invoke(
                {"messages": [{"role": "user", "content": message}]}
            )
            content = (
                result.get("messages", [])[-1].content
                if isinstance(result, dict)
                else getattr(result, "content", str(result))
            )
            response = str(content)
            prompt_tokens = estimate_tokens(message)
            self.thread_tokens[thread_id] = self.token_usage(thread_id) + (
                estimate_tokens(message) + estimate_tokens(response)
            )
            self.thread_prompt_tokens[thread_id] = (
                self.prompt_token_usage(thread_id) + prompt_tokens
            )
            return {"response": response, "mode": "live", "prompt_tokens": prompt_tokens}

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_profile_updates(message)
        if updates:
            self._update_profile(user_id, updates)

        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response)

        self.thread_tokens[thread_id] = self.token_usage(thread_id) + (
            estimate_tokens(message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.prompt_token_usage(thread_id) + prompt_tokens
        )
        return {"response": response, "mode": "offline", "prompt_tokens": prompt_tokens}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate the profile and compact thread context used for this turn."""
        profile = self.profile_store.read_text(user_id)
        context = self.compact_memory.context(thread_id)
        summary = str(context["summary"])
        messages = context["messages"]
        message_text = "\n".join(item["content"] for item in messages)
        return estimate_tokens("\n".join(part for part in (profile, summary, message_text) if part))

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Answer from persisted profile facts without access to benchmark labels."""
        facts = self._profile_facts(user_id)
        if not facts:
            return "Mình chưa có thông tin ổn định nào về bạn."

        normalized = unicodedata.normalize("NFC", message).casefold()
        selected: list[str] = []
        cues = {
            "name": ("tên", "là ai"),
            "location": ("ở đâu", "nơi ở", "đang sống", "đang ở", " ở "),
            "profession": ("nghề", "công việc", "làm gì", "chức danh"),
            "response_style": ("style", "phong cách", "kiểu trả lời", "trả lời", "giải thích", "bullet", "trade-off"),
            "interests": ("quan tâm", "thích gì", "mối quan tâm", "ai không"),
            "favorite_drink": ("đồ uống", "uống gì"),
            "favorite_food": ("món ăn", "ăn gì"),
            "pet": ("thú cưng", "nuôi con gì", "nuôi gì"),
        }
        for key, key_cues in cues.items():
            if key in facts and any(cue in normalized for cue in key_cues):
                selected.append(key)

        if not selected:
            selected = list(facts)
        return " ".join(f"{PROFILE_FIELDS[key]}: {facts[key]}." for key in selected)

    def _profile_facts(self, user_id: str) -> dict[str, str]:
        facts: dict[str, str] = {}
        for line in self.profile_store.read_text(user_id).splitlines():
            match = _PROFILE_LINE.match(line)
            if match and match.group(1) in PROFILE_FIELDS and match.group(2).strip():
                facts[match.group(1)] = match.group(2).strip()
        return facts

    def _update_profile(self, user_id: str, updates: dict[str, str]) -> None:
        content = self.profile_store.read_text(user_id)
        facts = self._profile_facts(user_id)
        if "response_style" in updates and "response_style" in facts:
            previous = facts["response_style"]
            current = updates["response_style"]
            if (
                previous.casefold() not in current.casefold()
                and current.casefold() not in previous.casefold()
            ):
                updates = {
                    **updates,
                    "response_style": f"{previous}; {current}",
                }
        facts.update(updates)
        unknown_lines = [
            line
            for line in content.splitlines()
            if not (
                (match := _PROFILE_LINE.match(line))
                and match.group(1) in PROFILE_FIELDS
            )
        ]
        lines = [*unknown_lines, *(f"{key}: {value}" for key, value in facts.items())]
        self.profile_store.write_text(user_id, "\n".join(lines))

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
