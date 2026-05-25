"""
llm-conversation-trim: Trim conversation message list to fit a token budget.

Preserves system messages at the front. Keeps the most recent messages (keep_last).
Pairs user+assistant messages together when trim_mode="pairs".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional


def _count_chars(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    total += len(block.get("text", ""))
    return total


@dataclass
class TrimResult:
    messages: list[dict[str, Any]]
    original_count: int
    trimmed_count: int
    kept_count: int

    @property
    def was_trimmed(self) -> bool:
        return self.trimmed_count > 0


def trim(
    messages: list[dict[str, Any]],
    max_tokens: Optional[int] = None,
    max_chars: Optional[int] = None,
    keep_last: int = 0,
    keep_system: bool = True,
    trim_mode: str = "messages",
    chars_per_token: float = 4.0,
    token_counter: Optional[Callable[[list[dict[str, Any]]], int]] = None,
) -> TrimResult:
    """
    Trim ``messages`` to fit within a token/char budget.

    Parameters
    ----------
    messages:
        List of role/content message dicts.
    max_tokens:
        Hard cap in tokens (approximate via ``chars_per_token`` unless
        ``token_counter`` is provided).
    max_chars:
        Hard cap in characters (alternative to max_tokens).
    keep_last:
        Always keep the last N non-system messages regardless of budget.
    keep_system:
        Keep system messages at the front.
    trim_mode:
        ``"messages"``: remove oldest one at a time.
        ``"pairs"``: remove oldest user+assistant pair together.
    chars_per_token:
        Used for approximate token count when no counter supplied.
    token_counter:
        Optional fn(messages) -> int for exact token counting.
    """
    if max_tokens is None and max_chars is None:
        return TrimResult(
            messages=list(messages),
            original_count=len(messages),
            trimmed_count=0,
            kept_count=len(messages),
        )

    # Determine effective char budget
    if max_chars is not None:
        budget_chars = max_chars
    else:
        assert max_tokens is not None
        budget_chars = int(max_tokens * chars_per_token)

    original_count = len(messages)

    # Separate system messages
    system_msgs: list[dict[str, Any]] = []
    non_system: list[dict[str, Any]] = []
    if keep_system:
        for msg in messages:
            if msg.get("role") == "system":
                system_msgs.append(msg)
            else:
                non_system.append(msg)
    else:
        non_system = list(messages)

    # Always-keep tail
    if keep_last > 0 and len(non_system) > keep_last:
        tail = non_system[-keep_last:]
        candidate = non_system[:-keep_last]
    else:
        tail = []
        candidate = list(non_system)

    # Trim candidate until budget satisfied
    def _total_chars(sys_m: list, cand: list, tail_m: list) -> int:
        if token_counter is not None:
            return token_counter(sys_m + cand + tail_m) * int(chars_per_token)
        return _count_chars(sys_m + cand + tail_m)

    while candidate and _total_chars(system_msgs, candidate, tail) > budget_chars:
        if trim_mode == "pairs" and len(candidate) >= 2:
            candidate = candidate[2:]
        else:
            candidate = candidate[1:]

    result = system_msgs + candidate + tail
    kept = len(result)
    trimmed = original_count - kept

    return TrimResult(
        messages=result,
        original_count=original_count,
        trimmed_count=trimmed,
        kept_count=kept,
    )


def trim_to_last_n(messages: list[dict[str, Any]], n: int, keep_system: bool = True) -> list[dict[str, Any]]:
    """Keep system messages + last N non-system messages."""
    if keep_system:
        system = [m for m in messages if m.get("role") == "system"]
        rest = [m for m in messages if m.get("role") != "system"]
        return system + rest[-n:]
    return messages[-n:]


__all__ = ["trim", "trim_to_last_n", "TrimResult"]
