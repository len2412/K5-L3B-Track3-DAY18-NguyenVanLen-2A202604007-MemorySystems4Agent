from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def make_config(tmp_path: Path) -> LabConfig:
    """Use each test's temporary directory and a small compaction threshold."""

    return replace(
        load_config(tmp_path),
        state_dir=tmp_path / "runtime",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    profiles = config.state_dir / "profiles"
    store = UserProfileStore(profiles)
    assert store.file_size("mai") == 0

    original = "# Hồ sơ\nĐồ uống: trà sen.\nGhi chú cũ: trà sen.\n"
    path = store.write_text("mai", original)
    assert path.name == "User.md" and path.is_relative_to(profiles)
    assert path.read_text(encoding="utf-8") == original

    updated = original + "Món ăn: bánh xèo.\n"
    store.write_text("mai", updated)
    assert store.read_text("mai") == updated
    store.write_text("minh", "Đồ uống: cà phê.\n")

    assert store.edit_text("mai", "trà sen", "trà gừng") is True
    assert store.edit_text("mai", "nước ép", "sữa") is False
    expected = "# Hồ sơ\nĐồ uống: trà gừng.\nGhi chú cũ: trà sen.\nMón ăn: bánh xèo.\n"
    reopened = UserProfileStore(profiles)
    assert reopened.read_text("mai") == expected
    assert reopened.file_size("mai") == len(expected.encode("utf-8"))
    assert reopened.read_text("minh") == "Đồ uống: cà phê.\n"


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    memory = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    short_history = [
        {"role": "user", "content": "Tôi tên là Lê Bảo Chi."},
        {"role": "assistant", "content": "Chào bạn."},
        {"role": "user", "content": "Mình đang ghi chú."},
    ]
    for message in short_history:
        memory.append("notes", message["role"], message["content"])
    assert memory.compaction_count("notes") == 0
    assert memory.context("notes")["messages"] == short_history

    long_history = [
        {"role": "user", "content": "Tài liệu mô tả các bước xử lý hàng đợi. " * 20},
        {"role": "assistant", "content": "Chi tiết cách theo dõi từng bước xử lý. " * 20},
        {"role": "user", "content": "Mình sẽ kiểm tra lại thời gian xử lý."},
    ]
    for message in long_history:
        memory.append("notes", message["role"], message["content"])

    context = memory.context("notes")
    assert context["compactions"] == memory.compaction_count("notes") >= 2
    assert "Lê Bảo Chi" in context["summary"]
    assert context["messages"] == long_history[-2:]
    memory.append("other", "user", "Chào bạn.")
    assert memory.context("other") == {
        "messages": [{"role": "user", "content": "Chào bạn."}],
        "summary": "",
        "compactions": 0,
    }


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    fact = "Tôi tên là Phạm Mai Hương. Tôi sống ở Bến Tre."
    question = "Mình tên gì và ở đâu?"

    baseline.reply("reader", "intro", fact)
    same_thread = baseline.reply("reader", "intro", question)["response"]
    fresh_thread = baseline.reply("reader", "baseline-recall", question)["response"]
    assert "Phạm Mai Hương" in same_thread and "Bến Tre" in same_thread
    assert "Phạm Mai Hương" not in fresh_thread and "Bến Tre" not in fresh_thread

    advanced.reply("reader", "intro", fact)
    advanced.reply("reader", "move", "Tôi không còn ở Bến Tre, giờ chuyển sang sống ở Trà Vinh.")
    advanced.reply("reader", "trip", "Tôi đang ở Mỹ Tho để đi họp.")
    restarted = AdvancedAgent(config, force_offline=True)
    recalled = restarted.reply("reader", "advanced-recall", question)["response"]
    assert "Phạm Mai Hương" in recalled and "Trà Vinh" in recalled
    assert "Bến Tre" not in recalled and "Mỹ Tho" not in recalled


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    thread = "design-notes"
    messages = ["Tôi tên là Lê Bảo Chi."]
    messages.extend(
        f"Ghi chú số {index}. " + "Nhóm đang mô tả cách theo dõi độ trễ của hệ thống qua từng bước. " * 12
        for index in range(24)
    )
    for message in messages:
        baseline.reply("reader", thread, message)
        advanced.reply("reader", thread, message)

    assert baseline.compaction_count(thread) == 0
    assert advanced.compaction_count(thread) > 0
    user_tokens = sum(estimate_tokens(message) for message in messages)
    assert user_tokens <= advanced.prompt_token_usage(thread) < baseline.prompt_token_usage(thread)
