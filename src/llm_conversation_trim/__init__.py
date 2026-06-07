"""
llm-conversation-trim: Trim a conversation message list to fit a token/char budget.

Preserves system messages at the front. Keeps the most recent messages
(``keep_last``). Pairs user+assistant messages together when ``trim_mode="pairs"``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

__version__ = "0.1.0"

# Supported values for the ``trim_mode`` argument of :func:`trim`.
TRIM_MODES = ("messages", "pairs")


def _count_chars(messages: list[dict[str, Any]]) -> int:
    """Return the total number of characters in ``messages``.

    String ``content`` is counted directly. List ``content`` (the multimodal
    block format used by some providers) is counted by summing the ``text``
    field of each dict block; non-text blocks contribute nothing.
    """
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
    """Outcome of a :func:`trim` call.

    Attributes
    ----------
    messages:
        The trimmed list of messages, in original order.
    original_count:
        Number of messages passed in.
    trimmed_count:
        Number of messages that were removed.
    kept_count:
        Number of messages that remain (``len(messages)``).
    """

    messages: list[dict[str, Any]]
    original_count: int
    trimmed_count: int
    kept_count: int

    @property
    def was_trimmed(self) -> bool:
        """``True`` if at least one message was removed."""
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
    """Trim ``messages`` to fit within a token/char budget.

    Oldest messages are dropped first until the remaining conversation fits the
    budget. System messages (when ``keep_system`` is ``True``) and the last
    ``keep_last`` non-system messages are always retained, even if that means
    the budget is exceeded.

    Parameters
    ----------
    messages:
        List of ``{"role": ..., "content": ...}`` message dicts. ``content``
        may be a string or a list of multimodal blocks.
    max_tokens:
        Hard cap in tokens. Token usage is approximated from the character
        count via ``chars_per_token`` unless ``token_counter`` is supplied.
    max_chars:
        Hard cap in characters (an alternative to ``max_tokens``). If both are
        given, ``max_chars`` takes precedence.
    keep_last:
        Always keep the last N non-system messages regardless of budget.
        Values <= 0 mean "no forced tail".
    keep_system:
        Keep system messages at the front and exclude them from being trimmed.
        Note that retained system messages still count toward the budget, so a
        very large system prompt can still cause more non-system messages to be
        dropped.
    trim_mode:
        ``"messages"`` removes the oldest message one at a time.
        ``"pairs"`` removes the oldest two messages together (e.g. a
        user+assistant turn). Any other value raises :class:`ValueError`.
    chars_per_token:
        Average characters per token, used to convert between the two units
        when no exact ``token_counter`` is supplied.
    token_counter:
        Optional ``fn(messages) -> int`` for exact token counting. When given,
        the budget is evaluated in tokens and ``max_tokens`` must be used
        (``max_chars`` would mix units).

    Returns
    -------
    TrimResult
        The trimmed messages plus counts describing what happened.

    Raises
    ------
    ValueError
        If ``trim_mode`` is not one of :data:`TRIM_MODES`; if a supplied budget
        (``max_tokens`` / ``max_chars`` / ``chars_per_token``) is negative or
        non-positive; or if ``token_counter`` is combined with ``max_chars``.
    """
    if trim_mode not in TRIM_MODES:
        raise ValueError(
            f"trim_mode must be one of {TRIM_MODES!r}, got {trim_mode!r}"
        )
    if chars_per_token <= 0:
        raise ValueError(f"chars_per_token must be > 0, got {chars_per_token!r}")
    if max_tokens is not None and max_tokens < 0:
        raise ValueError(f"max_tokens must be >= 0, got {max_tokens!r}")
    if max_chars is not None and max_chars < 0:
        raise ValueError(f"max_chars must be >= 0, got {max_chars!r}")
    if token_counter is not None and max_chars is not None:
        raise ValueError(
            "token_counter measures tokens and cannot be combined with "
            "max_chars; pass max_tokens instead"
        )

    original_count = len(messages)

    # No budget supplied: nothing to trim.
    if max_tokens is None and max_chars is None:
        return TrimResult(
            messages=list(messages),
            original_count=original_count,
            trimmed_count=0,
            kept_count=original_count,
        )

    # Measure and compare in a single, consistent unit.
    #
    # When an exact ``token_counter`` is supplied we work in tokens against the
    # ``max_tokens`` budget. Otherwise we work in characters, converting a
    # ``max_tokens`` cap to characters via ``chars_per_token`` when needed.
    # Mixing the two (e.g. comparing a token count against a character budget)
    # would mis-trim, so the budget and the measurement always share a unit.
    if token_counter is not None:
        measure: Callable[[list[dict[str, Any]]], int] = token_counter
        assert max_tokens is not None  # guarded above: max_chars is rejected
        budget = max_tokens
    else:
        measure = _count_chars
        if max_chars is not None:
            budget = max_chars
        else:
            assert max_tokens is not None
            budget = int(max_tokens * chars_per_token)

    # Separate system messages (kept at the front, excluded from trimming).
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

    # Always-keep tail.
    if keep_last > 0 and len(non_system) > keep_last:
        tail = non_system[-keep_last:]
        candidate = non_system[:-keep_last]
    else:
        tail = []
        candidate = list(non_system)

    def _total(cand: list[dict[str, Any]]) -> int:
        return measure(system_msgs + cand + tail)

    # Drop oldest messages until the budget is satisfied (or nothing is left
    # to drop).
    while candidate and _total(candidate) > budget:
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


def trim_to_last_n(
    messages: list[dict[str, Any]],
    n: int,
    keep_system: bool = True,
) -> list[dict[str, Any]]:
    """Keep system messages plus the last ``n`` non-system messages.

    Parameters
    ----------
    messages:
        List of message dicts.
    n:
        Number of trailing non-system messages to keep. ``n <= 0`` keeps none.
    keep_system:
        If ``True``, retain all system messages at the front in addition to the
        last ``n`` non-system messages. If ``False``, simply return the last
        ``n`` messages regardless of role.

    Returns
    -------
    list[dict[str, Any]]
        The retained messages, in original order.
    """
    if n <= 0:
        if keep_system:
            return [m for m in messages if m.get("role") == "system"]
        return []
    if keep_system:
        system = [m for m in messages if m.get("role") == "system"]
        rest = [m for m in messages if m.get("role") != "system"]
        return system + rest[-n:]
    return messages[-n:]


__all__ = ["trim", "trim_to_last_n", "TrimResult", "TRIM_MODES", "__version__"]
