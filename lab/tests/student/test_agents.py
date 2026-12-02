from __future__ import annotations

from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, extract_profile_updates


def make_config(tmp_path: Path):
    config = load_config(tmp_path)
    config.state_dir = tmp_path / "state"
    config.compact_threshold_tokens = 80
    config.compact_keep_messages = 2
    return config


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    path = store.write_text("alice", "Nơi ở: Huế")
    store.write_text("bob", "Nơi ở: Đà Nẵng")

    assert path.is_file()
    assert store.edit_text("alice", "Huế", "Nha Trang") is True
    assert store.read_text("alice") == "Nơi ở: Nha Trang"
    assert store.edit_text("alice", "không có", "x") is False
    assert store.read_text("bob") == "Nơi ở: Đà Nẵng"


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("long", "user", "Mình tên là An.")
    for index in range(12):
        manager.append("long", "user", "Chi tiết hội thoại dài để kiểm tra memory. " * 8 + str(index))

    context = manager.context("long")
    assert manager.compaction_count("long") > 0
    assert len(context["messages"]) == 2
    assert "An" in context["summary"]


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    advanced.reply("alice", "learn", "Mình tên là An.")
    baseline.reply("alice", "learn", "Mình tên là An.")

    advanced_answer = AdvancedAgent(config, force_offline=True).reply(
        "alice", "fresh", "Mình tên gì?"
    )["response"]
    baseline_answer = baseline.reply("alice", "fresh", "Mình tên gì?")["response"]

    assert "An" in advanced_answer
    assert "An" not in baseline_answer


def test_profile_corrections_keep_current_facts_and_preferences(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply(
        "alice",
        "learn",
        "Mình đang làm backend engineer. Mình muốn bạn trả lời ngắn gọn, rõ ý.",
    )
    agent.reply(
        "alice",
        "learn",
        "Mình không còn làm backend engineer nữa, giờ chuyển sang MLOps engineer.",
    )
    agent.reply("alice", "learn", "Hãy trả lời thành bullet ngắn.")
    agent.reply("alice", "learn", "Hà Nội chỉ là nơi đi họp.")

    answer = agent.reply(
        "alice", "fresh", "Mình làm nghề gì và thích style trả lời nào?"
    )["response"]
    facts = extract_profile_updates("Mình có sống ở Hà Nội không?")

    assert "MLOps engineer" in answer
    assert "backend engineer" not in answer
    assert "ngắn gọn" in answer and "bullet" in answer
    assert "Hà Nội" not in agent.profile_store.read_text("alice")
    assert facts == {}


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(24):
        message = "Chi tiết kỹ thuật trong hội thoại dài. " * 12 + str(index)
        baseline.reply("reader", "long", message)
        advanced.reply("reader", "long", message)

    assert advanced.compaction_count("long") > 0
    assert advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
