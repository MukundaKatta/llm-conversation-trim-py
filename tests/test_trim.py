import pytest
from llm_conversation_trim import trim_messages, keep_last_n, TrimResult


def msg(role, content):
    return {"role": role, "content": content}


def tool_use_msg(tool_id="t1"):
    return {"role": "assistant", "content": [{"type": "tool_use", "id": tool_id, "name": "fn", "input": {}}]}


def tool_result_msg(tool_id="t1"):
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": "ok"}]}


# ---------------------------------------------------------------------------
# Basic trimming
# ---------------------------------------------------------------------------

def test_empty_messages():
    r = trim_messages([], max_messages=5)
    assert r.messages == []
    assert r.dropped_count == 0


def test_no_limits_returns_all():
    msgs = [msg("user", "hi"), msg("assistant", "hello")]
    r = trim_messages(msgs)
    assert r.trimmed_count == 2
    assert r.dropped_count == 0


def test_trim_by_max_messages():
    msgs = [msg("user", str(i)) for i in range(10)]
    r = trim_messages(msgs, max_messages=4)
    assert r.trimmed_count <= 4
    assert r.dropped_count >= 6


def test_trim_keeps_most_recent():
    msgs = [msg("user", str(i)) for i in range(10)]
    r = trim_messages(msgs, max_messages=3)
    contents = [m["content"] for m in r.messages]
    assert "9" in contents


def test_trim_drops_oldest_first():
    msgs = [msg("user", str(i)) for i in range(10)]
    r = trim_messages(msgs, max_messages=3)
    contents = [m["content"] for m in r.messages]
    assert "0" not in contents


# ---------------------------------------------------------------------------
# System message preservation
# ---------------------------------------------------------------------------

def test_system_message_preserved():
    msgs = [msg("system", "You are helpful")] + [msg("user", str(i)) for i in range(8)]
    r = trim_messages(msgs, max_messages=3, keep_system=True)
    assert r.messages[0]["role"] == "system"
    assert r.messages[0]["content"] == "You are helpful"


def test_system_message_dropped_when_disabled():
    msgs = [msg("system", "sys")] + [msg("user", str(i)) for i in range(6)]
    r = trim_messages(msgs, max_messages=2, keep_system=False)
    assert all(m["role"] != "system" for m in r.messages)


def test_system_only_no_crash():
    msgs = [msg("system", "sys")]
    r = trim_messages(msgs, max_messages=1, keep_system=True)
    assert r.messages[0]["role"] == "system"


# ---------------------------------------------------------------------------
# Tool pair preservation
# ---------------------------------------------------------------------------

def test_tool_pair_kept_together():
    tu = tool_use_msg("t1")
    tr = tool_result_msg("t1")
    msgs = [msg("user", "A"), msg("user", "B"), tu, tr]
    r = trim_messages(msgs, max_messages=2)
    roles_contents = [(m.get("role"), str(m.get("content"))) for m in r.messages]
    # tool pair should still be present
    assert any("tool_use" in str(m) for m in r.messages)
    assert any("tool_result" in str(m) for m in r.messages)


def test_tool_pair_not_split():
    msgs = [msg("user", str(i)) for i in range(4)] + [tool_use_msg(), tool_result_msg()]
    r = trim_messages(msgs, max_messages=2)
    has_use = any("tool_use" in str(m) for m in r.messages)
    has_result = any("tool_result" in str(m) for m in r.messages)
    # either both present or both absent
    assert has_use == has_result


def test_non_paired_dropped_before_paired():
    ordinary = [msg("user", "plain")]
    pair = [tool_use_msg(), tool_result_msg()]
    msgs = ordinary + pair
    r = trim_messages(msgs, max_messages=2)
    # pair should survive; plain should be dropped
    assert any("tool_use" in str(m) for m in r.messages)


# ---------------------------------------------------------------------------
# Token-based trimming
# ---------------------------------------------------------------------------

def simple_counter(messages):
    return sum(len(str(m)) for m in messages)


def test_token_trim():
    msgs = [msg("user", "x" * 100) for _ in range(5)]
    r = trim_messages(msgs, max_tokens=200, token_counter=simple_counter)
    assert simple_counter(r.messages) <= 200


def test_token_trim_without_counter_ignores_limit():
    msgs = [msg("user", "x" * 100) for _ in range(5)]
    r = trim_messages(msgs, max_tokens=1)
    # No counter provided — limit ignored
    assert r.trimmed_count == 5


# ---------------------------------------------------------------------------
# TrimResult fields
# ---------------------------------------------------------------------------

def test_trim_result_counts():
    msgs = [msg("user", str(i)) for i in range(10)]
    r = trim_messages(msgs, max_messages=4)
    assert r.original_count == 10
    assert r.trimmed_count + r.dropped_count == 10


def test_trim_result_no_drop():
    msgs = [msg("user", "a"), msg("assistant", "b")]
    r = trim_messages(msgs, max_messages=10)
    assert r.dropped_count == 0


# ---------------------------------------------------------------------------
# keep_last_n helper
# ---------------------------------------------------------------------------

def test_keep_last_n_basic():
    msgs = [msg("user", str(i)) for i in range(10)]
    result = keep_last_n(msgs, 3)
    assert len(result) <= 3
    assert result[-1]["content"] == "9"


def test_keep_last_n_preserves_system():
    msgs = [msg("system", "sys")] + [msg("user", str(i)) for i in range(5)]
    result = keep_last_n(msgs, 2)
    assert result[0]["role"] == "system"


def test_keep_last_n_fewer_than_n():
    msgs = [msg("user", "a"), msg("assistant", "b")]
    result = keep_last_n(msgs, 10)
    assert len(result) == 2


# ---------------------------------------------------------------------------
# Middle drop strategy
# ---------------------------------------------------------------------------

def test_middle_drop_strategy():
    msgs = [msg("user", str(i)) for i in range(10)]
    r = trim_messages(msgs, max_messages=5, drop_strategy="middle")
    assert r.trimmed_count <= 5
    # Should preserve both ends
    contents = [m["content"] for m in r.messages]
    assert "0" in contents or "9" in contents
