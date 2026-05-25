# llm-conversation-trim-py

Smart conversation window management that preserves tool use/result pairs.

```bash
pip install llm-conversation-trim-py
```

## Quick start

```python
from llm_conversation_trim import trim_messages, keep_last_n

messages = [...]  # long conversation history

# Keep the 20 most recent messages (never splits tool pairs)
short = keep_last_n(messages, 20)

# Full control
result = trim_messages(
    messages,
    max_messages=10,
    keep_system=True,       # never drop a system message at index 0
    drop_strategy="oldest", # or "middle"
)
print(f"Dropped {result.dropped_count} messages")
```

## Token-based trimming

```python
def count_tokens(msgs):
    return sum(len(str(m)) for m in msgs)  # swap in tiktoken etc.

result = trim_messages(messages, max_tokens=4000, token_counter=count_tokens)
```

## API

```python
trim_messages(
    messages,
    *,
    max_messages=None,       # hard cap on message count
    max_tokens=None,         # token budget (requires token_counter)
    token_counter=None,      # callable(list[dict]) -> int
    keep_system=True,        # preserve system message at index 0
    drop_strategy="oldest",  # "oldest" | "middle"
) -> TrimResult

TrimResult.messages        # list[dict] — trimmed conversation
TrimResult.original_count  # int
TrimResult.trimmed_count   # int
TrimResult.dropped_count   # int

keep_last_n(messages, n, *, keep_system=True) -> list[dict]
```

## Tool pair safety

Messages that are part of a `tool_use` / `tool_result` pair are **never split** — both are kept or both are dropped. Plain messages are always preferred for dropping first.

## Zero dependencies
