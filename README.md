# llm-conversation-trim-py

[![CI](https://github.com/MukundaKatta/llm-conversation-trim-py/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/llm-conversation-trim-py/actions/workflows/ci.yml)

Trim LLM conversation history to fit a token or character budget.

When a chat conversation grows past a model's context window, the oldest turns
have to go. `llm-conversation-trim-py` does this for you with a single function:
it drops the oldest messages first while keeping your system prompt and the most
recent turns, and it works with the plain `{"role": ..., "content": ...}` message
format used by OpenAI, Anthropic, and most other providers.

- Zero dependencies — pure standard library.
- Budget by approximate tokens, exact tokens (bring your own tokenizer), or raw
  characters.
- Always keep the system prompt and the last *N* messages.
- Optionally trim whole user+assistant turns together so you never strip a reply
  from its question.

## Install

```
pip install llm-conversation-trim-py
```

## Usage

```python
from llm_conversation_trim import trim, trim_to_last_n

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the capital of France?"},
    {"role": "assistant", "content": "The capital of France is Paris."},
    {"role": "user", "content": "And of Italy?"},
    {"role": "assistant", "content": "The capital of Italy is Rome."},
    {"role": "user", "content": "Thanks!"},
]

# Trim to roughly 20 tokens, always keeping the last 2 messages.
result = trim(messages, max_tokens=20, keep_last=2)

print(result.was_trimmed)    # True
print(result.trimmed_count)  # number of messages removed
print(result.kept_count)     # number of messages remaining
for m in result.messages:
    print(m["role"])         # system, user, assistant, user
```

### Trim by character budget

```python
result = trim(messages, max_chars=4000)
```

### Trim whole turns together

Use `trim_mode="pairs"` to drop the oldest two messages (e.g. a user question and
its assistant answer) as a unit, so you never leave a dangling reply:

```python
result = trim(messages, max_chars=4000, trim_mode="pairs")
```

### Exact token counting

By default tokens are estimated from the character count using `chars_per_token`
(4.0 by default). Pass your own `token_counter` for exact counts. The callable
receives the full message list and returns an integer token count:

```python
import tiktoken

enc = tiktoken.encoding_for_model("gpt-4o")

def count_tokens(msgs):
    return sum(len(enc.encode(m.get("content", ""))) for m in msgs)

result = trim(messages, max_tokens=500, token_counter=count_tokens)
```

When `token_counter` is supplied you must budget with `max_tokens` (not
`max_chars`) — mixing units raises `ValueError`.

### Keep only the last N messages

```python
recent = trim_to_last_n(messages, n=4)  # system prompt + last 4 non-system turns
```

## API

### `trim(messages, *, max_tokens=None, max_chars=None, keep_last=0, keep_system=True, trim_mode="messages", chars_per_token=4.0, token_counter=None) -> TrimResult`

Drop the oldest messages until the conversation fits the budget.

| Parameter | Type | Description |
| --- | --- | --- |
| `messages` | `list[dict]` | Conversation as `{"role", "content"}` dicts. `content` may be a string or a list of multimodal blocks (`{"type": "text", "text": ...}`). |
| `max_tokens` | `int \| None` | Token budget. Approximated from characters unless `token_counter` is given. |
| `max_chars` | `int \| None` | Character budget (alternative to `max_tokens`). Takes precedence if both are given. |
| `keep_last` | `int` | Always keep the last *N* non-system messages, even if over budget. |
| `keep_system` | `bool` | Keep system messages at the front and never trim them. They still count toward the budget. |
| `trim_mode` | `"messages" \| "pairs"` | Remove one message at a time, or the oldest two together. |
| `chars_per_token` | `float` | Characters-per-token ratio for approximate token counting. Must be > 0. |
| `token_counter` | `Callable[[list[dict]], int] \| None` | Exact token counter. Requires `max_tokens`. |

If neither `max_tokens` nor `max_chars` is given, the messages are returned
unchanged. Raises `ValueError` for an unknown `trim_mode`, a negative budget, a
non-positive `chars_per_token`, or `token_counter` combined with `max_chars`.

### `trim_to_last_n(messages, n, keep_system=True) -> list[dict]`

Return all system messages (when `keep_system=True`) plus the last `n` non-system
messages. `n <= 0` keeps no non-system messages.

### `TrimResult`

A dataclass returned by `trim`:

| Attribute | Type | Description |
| --- | --- | --- |
| `messages` | `list[dict]` | The trimmed messages, in original order. |
| `original_count` | `int` | Number of messages passed in. |
| `trimmed_count` | `int` | Number of messages removed. |
| `kept_count` | `int` | Number of messages remaining. |
| `was_trimmed` | `bool` (property) | `True` if at least one message was removed. |

## Development

The package has no runtime dependencies and the test suite uses only the standard
library `unittest` module:

```
python -m unittest discover -s tests
```

## License

MIT
