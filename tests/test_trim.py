"""Unit tests for llm-conversation-trim-py.

Uses only the Python standard library (``unittest``). Run with::

    python3 -m unittest discover -s tests
"""
import os
import sys
import unittest

# Make the package importable when running the tests directly from a checkout
# (i.e. without installing the package first).
sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"),
)

from llm_conversation_trim import (  # noqa: E402
    TRIM_MODES,
    TrimResult,
    trim,
    trim_to_last_n,
)


def make_messages(n, role="user", length=10):
    return [{"role": role, "content": "x" * length} for _ in range(n)]


class NoBudgetTests(unittest.TestCase):
    def test_no_limit_returns_all(self):
        result = trim(make_messages(5))
        self.assertEqual(result.kept_count, 5)
        self.assertEqual(result.trimmed_count, 0)
        self.assertFalse(result.was_trimmed)

    def test_no_limit_returns_a_copy(self):
        msgs = make_messages(3)
        result = trim(msgs)
        self.assertIsNot(result.messages, msgs)
        self.assertEqual(result.messages, msgs)

    def test_empty_messages(self):
        result = trim([])
        self.assertEqual(result.kept_count, 0)
        self.assertEqual(result.original_count, 0)
        self.assertFalse(result.was_trimmed)


class CharBudgetTests(unittest.TestCase):
    def test_max_chars_trims(self):
        msgs = [{"role": "user", "content": "x" * 100}] * 5
        result = trim(msgs, max_chars=150)
        self.assertLess(result.kept_count, 5)
        self.assertTrue(result.was_trimmed)

    def test_max_chars_keeps_within_budget(self):
        msgs = [{"role": "user", "content": "x" * 100}] * 5
        result = trim(msgs, max_chars=250)
        total = sum(len(m["content"]) for m in result.messages)
        self.assertLessEqual(total, 250)

    def test_was_trimmed_false_when_fits(self):
        result = trim(make_messages(2), max_chars=10000)
        self.assertFalse(result.was_trimmed)

    def test_list_content_counted(self):
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "y" * 100}]}
            for _ in range(5)
        ]
        result = trim(msgs, max_chars=150)
        self.assertLess(result.kept_count, 5)


class TokenBudgetTests(unittest.TestCase):
    def test_max_tokens_trims(self):
        # 40 chars each ~= 10 tokens each at the default 4 chars/token.
        msgs = [{"role": "user", "content": "x" * 40}] * 5
        result = trim(msgs, max_tokens=20)
        self.assertLess(result.kept_count, 5)

    def test_chars_per_token_affects_budget(self):
        msgs = [{"role": "user", "content": "x" * 40}] * 5
        loose = trim(msgs, max_tokens=20, chars_per_token=10.0)
        tight = trim(msgs, max_tokens=20, chars_per_token=2.0)
        self.assertGreater(loose.kept_count, tight.kept_count)

    def test_custom_token_counter(self):
        msgs = make_messages(5)
        result = trim(msgs, max_tokens=3, token_counter=lambda m: len(m))
        self.assertEqual(result.kept_count, 3)

    def test_token_counter_with_max_chars_raises(self):
        with self.assertRaises(ValueError):
            trim(make_messages(1), max_chars=100, token_counter=lambda m: 1)


class SystemMessageTests(unittest.TestCase):
    def test_keep_system_at_front(self):
        system = {"role": "system", "content": "system prompt"}
        msgs = [system] + make_messages(10)
        result = trim(msgs, max_chars=50, keep_system=True)
        self.assertEqual(result.messages[0]["role"], "system")

    def test_system_message_always_retained(self):
        # System messages are never trimmed, even when the budget is exceeded;
        # they do, however, still count toward the budget (documented behavior).
        system = {"role": "system", "content": "s" * 1000}
        user = {"role": "user", "content": "u" * 10}
        result = trim([system, user], max_chars=30, keep_system=True)
        self.assertEqual(result.messages[0]["role"], "system")
        self.assertIn(system, result.messages)

    def test_system_fits_when_budget_allows(self):
        system = {"role": "system", "content": "s" * 10}
        user = {"role": "user", "content": "u" * 10}
        result = trim([system, user], max_chars=30, keep_system=True)
        self.assertEqual(result.kept_count, 2)

    def test_keep_system_false_counts_system(self):
        system = {"role": "system", "content": "s" * 100}
        msgs = [system] + [{"role": "user", "content": "u" * 100}] * 4
        result = trim(msgs, max_chars=150, keep_system=False)
        self.assertLess(result.kept_count, 5)


class KeepLastTests(unittest.TestCase):
    def test_keep_last_preserves_tail(self):
        msgs = [{"role": "user", "content": str(i) + "x" * 100} for i in range(10)]
        result = trim(msgs, max_chars=20, keep_last=3)
        self.assertGreaterEqual(result.kept_count, 3)
        kept = [m["content"] for m in result.messages]
        for m in msgs[-3:]:
            self.assertIn(m["content"], kept)

    def test_keep_last_can_exceed_budget(self):
        msgs = [{"role": "user", "content": "x" * 100}] * 5
        result = trim(msgs, max_chars=10, keep_last=2)
        # Budget is tiny but the forced tail is retained anyway.
        self.assertGreaterEqual(result.kept_count, 2)


class PairsModeTests(unittest.TestCase):
    def test_pairs_removed_two_at_a_time(self):
        msgs = []
        for _ in range(5):
            msgs.append({"role": "user", "content": "q" * 20})
            msgs.append({"role": "assistant", "content": "a" * 20})
        result = trim(msgs, max_chars=100, trim_mode="pairs")
        self.assertEqual(result.trimmed_count % 2, 0)

    def test_invalid_trim_mode_raises(self):
        with self.assertRaises(ValueError):
            trim(make_messages(3), max_chars=10, trim_mode="bogus")

    def test_modes_constant(self):
        self.assertIn("messages", TRIM_MODES)
        self.assertIn("pairs", TRIM_MODES)


class ValidationTests(unittest.TestCase):
    def test_negative_max_tokens_raises(self):
        with self.assertRaises(ValueError):
            trim(make_messages(1), max_tokens=-1)

    def test_negative_max_chars_raises(self):
        with self.assertRaises(ValueError):
            trim(make_messages(1), max_chars=-1)

    def test_non_positive_chars_per_token_raises(self):
        with self.assertRaises(ValueError):
            trim(make_messages(1), max_tokens=5, chars_per_token=0)


class CountConsistencyTests(unittest.TestCase):
    def test_kept_plus_trimmed_equals_original(self):
        result = trim(make_messages(10), max_chars=50)
        self.assertEqual(
            result.kept_count + result.trimmed_count, result.original_count
        )

    def test_original_count(self):
        result = trim(make_messages(5), max_chars=10000)
        self.assertEqual(result.original_count, 5)

    def test_result_is_dataclass(self):
        result = trim(make_messages(1), max_chars=10000)
        self.assertIsInstance(result, TrimResult)


class TrimToLastNTests(unittest.TestCase):
    def test_basic(self):
        result = trim_to_last_n(make_messages(10), n=3)
        self.assertEqual(len(result), 3)

    def test_keeps_system(self):
        system = {"role": "system", "content": "sys"}
        msgs = [system] + make_messages(10)
        result = trim_to_last_n(msgs, n=3, keep_system=True)
        self.assertEqual(result[0]["role"], "system")
        self.assertEqual(len(result), 4)

    def test_zero_keeps_none_without_system(self):
        result = trim_to_last_n(make_messages(5), n=0, keep_system=False)
        self.assertEqual(result, [])

    def test_zero_keeps_only_system(self):
        system = {"role": "system", "content": "sys"}
        msgs = [system] + make_messages(5)
        result = trim_to_last_n(msgs, n=0, keep_system=True)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["role"], "system")

    def test_n_larger_than_available(self):
        result = trim_to_last_n(make_messages(3), n=10, keep_system=False)
        self.assertEqual(len(result), 3)


if __name__ == "__main__":
    unittest.main()
