"""Tests for llm-conversation-trim-py."""
import pytest
from llm_conversation_trim import trim, trim_to_last_n, TrimResult


def make_messages(n: int, role: str = "user") -> list[dict]:
    return [{"role": role, "content": "x" * 10} for _ in range(n)]


def test_no_limit_returns_all():
    msgs = make_messages(5)
    result = trim(msgs)
    assert result.kept_count == 5
    assert result.trimmed_count == 0


def test_max_chars_trims():
    msgs = [{"role": "user", "content": "x" * 100}] * 5
    result = trim(msgs, max_chars=150)
    assert result.kept_count < 5
    assert result.was_trimmed


def test_max_tokens_trims():
    msgs = [{"role": "user", "content": "x" * 40}] * 5  # 40 chars each = 10 tokens each
    result = trim(msgs, max_tokens=20)
    assert result.kept_count < 5


def test_keep_system():
    system = {"role": "system", "content": "system prompt"}
    msgs = [system] + make_messages(10)
    result = trim(msgs, max_chars=50, keep_system=True)
    assert result.messages[0]["role"] == "system"


def test_system_not_counted_for_trim():
    system = {"role": "system", "content": "s" * 10}
    user = {"role": "user", "content": "u" * 10}
    result = trim([system, user], max_chars=30, keep_system=True)
    assert result.messages[0]["role"] == "system"


def test_keep_last():
    msgs = make_messages(10)
    result = trim(msgs, max_chars=20, keep_last=3)
    # last 3 should always be present
    assert result.kept_count >= 3
    kept_contents = [m["content"] for m in result.messages]
    for m in msgs[-3:]:
        assert m["content"] in kept_contents


def test_trim_mode_pairs():
    msgs = []
    for _ in range(5):
        msgs.append({"role": "user", "content": "q" * 20})
        msgs.append({"role": "assistant", "content": "a" * 20})
    result = trim(msgs, max_chars=100, trim_mode="pairs")
    # should remove in pairs
    assert result.trimmed_count % 2 == 0 or result.trimmed_count == 0


def test_was_trimmed_true():
    msgs = make_messages(10)
    result = trim(msgs, max_chars=20)
    assert result.was_trimmed is True


def test_was_trimmed_false():
    msgs = make_messages(2)
    result = trim(msgs, max_chars=10000)
    assert result.was_trimmed is False


def test_original_count():
    msgs = make_messages(5)
    result = trim(msgs, max_chars=10000)
    assert result.original_count == 5


def test_kept_plus_trimmed_equals_original():
    msgs = make_messages(10)
    result = trim(msgs, max_chars=50)
    assert result.kept_count + result.trimmed_count == result.original_count


def test_trim_to_last_n():
    msgs = make_messages(10)
    result = trim_to_last_n(msgs, n=3)
    assert len(result) == 3


def test_trim_to_last_n_keeps_system():
    system = {"role": "system", "content": "sys"}
    msgs = [system] + make_messages(10)
    result = trim_to_last_n(msgs, n=3, keep_system=True)
    assert result[0]["role"] == "system"
    assert len(result) == 4


def test_custom_token_counter():
    msgs = [{"role": "user", "content": "hello world"}]
    # custom counter that always returns 5
    result = trim(msgs, max_tokens=3, token_counter=lambda m: 5)
    # 5 tokens > max 3 — should trim everything
    assert result.kept_count == 0 or result.was_trimmed


def test_empty_messages():
    result = trim([])
    assert result.kept_count == 0
    assert result.was_trimmed is False
