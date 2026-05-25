"""llm-conversation-trim-py — smart conversation window management that preserves tool pairs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class TrimResult:
    messages: list[dict]
    original_count: int
    trimmed_count: int
    dropped_count: int


def _is_tool_use(msg: dict) -> bool:
    if msg.get("role") != "assistant":
        return False
    content = msg.get("content", [])
    if isinstance(content, list):
        return any(
            isinstance(b, dict) and b.get("type") == "tool_use"
            for b in content
        )
    return False


def _is_tool_result(msg: dict) -> bool:
    if msg.get("role") != "user":
        return False
    content = msg.get("content", [])
    if isinstance(content, list):
        return any(
            isinstance(b, dict) and b.get("type") == "tool_result"
            for b in content
        )
    return False


def _pair_indices(messages: list[dict]) -> set[int]:
    """Return indices of messages that are part of a tool_use / tool_result pair."""
    paired: set[int] = set()
    i = 0
    while i < len(messages):
        if _is_tool_use(messages[i]) and i + 1 < len(messages) and _is_tool_result(messages[i + 1]):
            paired.add(i)
            paired.add(i + 1)
            i += 2
        else:
            i += 1
    return paired


def trim_messages(
    messages: list[dict],
    *,
    max_messages: int | None = None,
    max_tokens: int | None = None,
    token_counter: Callable[[list[dict]], int] | None = None,
    keep_system: bool = True,
    drop_strategy: str = "oldest",
) -> TrimResult:
    """
    Trim a conversation history to fit within limits, always preserving tool pairs.

    Args:
        messages: The conversation messages to trim.
        max_messages: Maximum number of messages to keep (approximate — pairs kept together).
        max_tokens: Maximum token budget. Requires token_counter.
        token_counter: Callable that returns token count for a list of messages.
        keep_system: If True, never drop a system message at index 0.
        drop_strategy: 'oldest' (default) drops from the front; 'middle' drops from center.

    Returns:
        TrimResult with the trimmed message list and counts.
    """
    if not messages:
        return TrimResult(messages=[], original_count=0, trimmed_count=0, dropped_count=0)

    if max_messages is None and max_tokens is None:
        return TrimResult(
            messages=list(messages),
            original_count=len(messages),
            trimmed_count=len(messages),
            dropped_count=0,
        )

    result = list(messages)

    # Split off system message if keep_system
    system_msg: list[dict] = []
    if keep_system and result and result[0].get("role") == "system":
        system_msg = [result.pop(0)]

    def _can_drop(idx: int, paired: set[int]) -> bool:
        return idx not in paired

    # Apply max_messages limit first (token limit is layered on top)
    target = (max_messages - len(system_msg)) if max_messages else len(result)

    while len(result) > target:
        paired = _pair_indices(result)
        dropped = False

        if drop_strategy == "oldest":
            for i in range(len(result)):
                if _can_drop(i, paired):
                    result.pop(i)
                    dropped = True
                    break
        else:  # middle
            mid = len(result) // 2
            # Search outward from mid
            for offset in range(len(result)):
                for i in [mid - offset, mid + offset]:
                    if 0 <= i < len(result) and _can_drop(i, paired):
                        result.pop(i)
                        dropped = True
                        break
                if dropped:
                    break

        if not dropped:
            break  # Everything is paired — can't trim further

    # Apply token limit
    if max_tokens is not None and token_counter is not None:
        while True:
            current = token_counter(system_msg + result)
            if current <= max_tokens:
                break
            paired = _pair_indices(result)
            dropped = False
            for i in range(len(result)):
                if _can_drop(i, paired):
                    result.pop(i)
                    dropped = True
                    break
            if not dropped:
                break

    final = system_msg + result
    return TrimResult(
        messages=final,
        original_count=len(messages),
        trimmed_count=len(final),
        dropped_count=len(messages) - len(final),
    )


def keep_last_n(messages: list[dict], n: int, *, keep_system: bool = True) -> list[dict]:
    """Convenience wrapper: keep the last N messages, preserving tool pairs and system."""
    result = trim_messages(messages, max_messages=n, keep_system=keep_system)
    return result.messages


__all__ = ["trim_messages", "keep_last_n", "TrimResult"]
