from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return a deterministic response and update counters for this thread."""
        if not self.force_offline and self.langchain_agent is not None:
            result = self.langchain_agent.invoke({"messages": [{"role": "user", "content": message}]})
            content = result.get("messages", [])[-1].content if isinstance(result, dict) else getattr(result, "content", str(result))
            response = str(content)
            state = self.sessions.setdefault(thread_id, SessionState())
            state.messages.append({"role": "user", "content": message})
            state.messages.append({"role": "assistant", "content": response})
            prompt_tokens = sum(estimate_tokens(item["content"]) for item in state.messages)
            state.token_usage += estimate_tokens(message) + estimate_tokens(response)
            state.prompt_tokens_processed += prompt_tokens
            return {"response": response, "mode": "live", "prompt_tokens": prompt_tokens}

        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        state = self.sessions.get(thread_id)
        return state.token_usage if state else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        state = self.sessions.get(thread_id)
        return state.prompt_tokens_processed if state else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Keep short-term memory only in the exact thread."""
        state = self.sessions.setdefault(thread_id, SessionState())
        state.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(
            estimate_tokens(item["content"])
            for item in state.messages
        )
        state.prompt_tokens_processed += prompt_tokens

        facts: dict[str, str] = {}
        for item in state.messages:
            if item["role"] == "user":
                facts.update(extract_profile_updates(item["content"]))

        normalized = message.strip().casefold()
        if any(word in normalized for word in ("tên gì", "tên mình", "tên của mình")):
            response = f"Tên của bạn là {facts['name']}." if "name" in facts else "Mình chưa biết tên của bạn trong thread này."
        elif any(word in normalized for word in ("ở đâu", "nơi ở", "đang sống")):
            response = f"Bạn đang ở {facts['location']}." if "location" in facts else "Mình chưa biết bạn đang ở đâu trong thread này."
        elif any(word in normalized for word in ("nghề gì", "làm nghề", "nghề nghiệp")):
            response = f"Bạn làm nghề {facts['profession']}." if "profession" in facts else "Mình chưa biết nghề của bạn trong thread này."
        else:
            response = "Đã ghi nhận trong thread này."

        state.messages.append({"role": "assistant", "content": response})
        state.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "mode": "offline", "prompt_tokens": prompt_tokens}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
