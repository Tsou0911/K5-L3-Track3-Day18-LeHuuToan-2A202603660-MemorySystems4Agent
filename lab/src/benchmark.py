from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Load and minimally validate a dataset of benchmark conversations."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of conversations in {path}")
    for conversation in data:
        if not isinstance(conversation, dict):
            raise ValueError(f"Conversation entries must be objects in {path}")
        if not isinstance(conversation.get("user_id"), str):
            raise ValueError(f"Conversation is missing a string user_id in {path}")
        if not isinstance(conversation.get("turns"), list):
            raise ValueError(f"Conversation is missing a turns list in {path}")
        if not isinstance(conversation.get("recall_questions"), list):
            raise ValueError(f"Conversation is missing recall_questions in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Score exact expected fact coverage after Unicode and case normalization."""
    if not expected:
        return 0.0
    normalized_answer = unicodedata.normalize("NFC", answer).casefold()
    matches = [
        unicodedata.normalize("NFC", item).casefold() in normalized_answer
        for item in expected
    ]
    if all(matches):
        return 1.0
    return 0.5 if any(matches) else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Score expected-fact coverage on a 0–5 scale (not semantic model quality)."""
    if not answer.strip() or not expected:
        return 0.0
    normalized_answer = unicodedata.normalize("NFC", answer).casefold()
    matched = sum(
        unicodedata.normalize("NFC", item).casefold() in normalized_answer
        for item in expected
    )
    return 5.0 * matched / len(expected)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Run training and immediate fresh-thread recalls over one dataset."""
    users = {conversation["user_id"] for conversation in conversations}
    profile_sizes_before = {
        user_id: agent.memory_file_size(user_id) for user_id in users
    }
    thread_ids: set[str] = set()
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conversation_index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        conversation_id = conversation.get("id", conversation_index)
        training_thread = f"train:{conversation_index}:{conversation_id}"
        thread_ids.add(training_thread)
        for message in conversation["turns"]:
            if not isinstance(message, str):
                raise ValueError("Conversation turns must contain strings")
            agent.reply(user_id, training_thread, message)

        for index, question in enumerate(conversation["recall_questions"]):
            if not isinstance(question, dict) or not isinstance(question.get("question"), str):
                raise ValueError("Recall entries must contain a question string")
            expected = question.get("expected_contains", [])
            if not isinstance(expected, list) or not all(isinstance(item, str) for item in expected):
                raise ValueError("expected_contains must be a list of strings")
            recall_thread = f"recall:{conversation_index}:{index}"
            thread_ids.add(recall_thread)
            answer = agent.reply(user_id, recall_thread, question["question"])["response"]
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    token_total = sum(agent.token_usage(thread_id) for thread_id in thread_ids)
    prompt_total = sum(agent.prompt_token_usage(thread_id) for thread_id in thread_ids)
    memory_growth = sum(
        agent.memory_file_size(user_id) - profile_sizes_before[user_id]
        for user_id in users
    )
    compactions = sum(agent.compaction_count(thread_id) for thread_id in thread_ids)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=token_total,
        prompt_tokens_processed=prompt_total,
        recall_score=sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
        response_quality=sum(quality_scores) / len(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=memory_growth,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a Markdown table with the six contract metrics."""
    headers = (
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    )
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                (
                    row.agent_name,
                    str(row.agent_tokens_only),
                    str(row.prompt_tokens_processed),
                    f"{row.recall_score:.3f}",
                    f"{row.response_quality:.2f}",
                    str(row.memory_growth_bytes),
                    str(row.compactions),
                )
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    suites = (
        ("Standard benchmark", config.data_dir / "conversations.json"),
        ("Long-context stress benchmark", config.data_dir / "advanced_long_context.json"),
    )
    agent_types = (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent))
    for suite_name, path in suites:
        conversations = load_conversations(path)
        print(f"## {suite_name}\n")
        rows: list[BenchmarkRow] = []
        for agent_name, agent_type in agent_types:
            with TemporaryDirectory(prefix="memory-lab-") as temporary_dir:
                suite_config = replace(config, state_dir=Path(temporary_dir))
                agent = agent_type(suite_config, force_offline=True)
                rows.append(
                    run_agent_benchmark(agent_name, agent, conversations, suite_config)
                )
        print(format_rows(rows))
        print()


if __name__ == "__main__":
    main()
