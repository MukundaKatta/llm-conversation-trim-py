# llm-conversation-trim-py

Trim LLM conversation history to fit token/character budgets.

## Install

```
pip install llm-conversation-trim-py
```

## Usage

```python
from llm_conversation_trim import trim, TrimResult

messages = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi there!"},
    # ... many more messages ...
]

result = trim(messages, max_tokens=1000, keep_last=2)
print(result.messages)
print(result.trimmed_count)
print(result.was_trimmed)

# Trim by character budget
result = trim(messages, max_chars=4000, trim_mode="pairs")

# Custom token counter
result = trim(messages, max_tokens=500, token_counter=my_tokenizer)
```
