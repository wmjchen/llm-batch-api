"""Token counting estimate (tokencount.py) — plan T8.

The estimate is the **pre-send TPM reservation** (spec §6 reserve-then-reconcile):
the dispatcher reserves this many tokens against the per-key 60s window before
sending the upstream request, then replaces it with ``usage.total_tokens`` if
the response carries usage (T8 limiters reconcile, T12 dispatch path).

These tests pin the formula numbers so a future refactor of the chat framing
constants / embeddings overhead does not silently drift the budget accounting
in a direction that over-states headroom (under-counting would let upstream
429s through, which spec §3.4 treats as a hard caller-visible guarantee).
"""

from __future__ import annotations

import tiktoken

from batch_llm_api.tokencount import estimate_prompt_tokens


def _enc(model: str) -> tiktoken.Encoding:
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


# --- chat completions --------------------------------------------------------


def test_estimate_chat_counts_message_framing_tokens() -> None:
    # "hello" encodes to 1 token in cl100k_base. With one user message we
    # expect: tokens_per_message (3) + len("hello") (1) + len("user") (1)
    #         + assistant primer (3) = 8.
    body = {"messages": [{"role": "user", "content": "hello"}]}
    n = estimate_prompt_tokens(body, "gpt-4o-mini")
    assert n == 3 + 1 + 1 + 3


def test_estimate_chat_grows_with_more_messages() -> None:
    one = estimate_prompt_tokens(
        {"messages": [{"role": "user", "content": "hello"}]}, "gpt-4o-mini"
    )
    two = estimate_prompt_tokens(
        {
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi there"},
            ]
        },
        "gpt-4o-mini",
    )
    # The second message contributes its framing + the encoded assistant
    # content; the primer is added once, so the delta is exactly
    # ``tokens_per_message + len(role) + len(content)``.
    enc = _enc("gpt-4o-mini")
    expected_delta = 3 + len(enc.encode("assistant")) + len(enc.encode("hi there"))
    assert two - one == expected_delta


def test_estimate_chat_name_field_adds_one_extra() -> None:
    # A message carrying ``name`` contributes tokens_per_name (1) on top of
    # the encoded name string; this secures the spec §6 sub-overhead so named
    # tool-call-style messages don't under-reserve.
    without = estimate_prompt_tokens(
        {"messages": [{"role": "user", "content": "hi"}]}, "gpt-4o-mini"
    )
    with_name = estimate_prompt_tokens(
        {"messages": [{"role": "user", "content": "hi", "name": "alice"}]},
        "gpt-4o-mini",
    )
    enc = _enc("gpt-4o-mini")
    assert with_name - without == 1 + len(enc.encode("alice"))


def test_estimate_chat_tool_calls_encoded_as_json() -> None:
    # Non-string scalar content (``tool_calls`` as a list/dict) must contribute
    # something deterministic rather than 0; we encode the JSON form so a
    # structured tool call reserves a positive number of tokens.
    body = {
        "messages": [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'},
                    }
                ],
            }
        ]
    }
    n = estimate_prompt_tokens(body, "gpt-4o-mini")
    enc = _enc("gpt-4o-mini")
    import json

    expected_json = json.dumps(body["messages"][0]["tool_calls"], ensure_ascii=False)
    expected = 3 + len(enc.encode(expected_json)) + len(enc.encode("assistant")) + 3
    assert n == expected
    assert n > 0


def test_estimate_chat_null_content_skipped() -> None:
    body = {"messages": [{"role": "assistant", "content": None}]}
    n = estimate_prompt_tokens(body, "gpt-4o-mini")
    enc = _enc("gpt-4o-mini")
    # framing + assistant role + primer, no content contribution.
    assert n == 3 + len(enc.encode("assistant")) + 3


# --- embeddings --------------------------------------------------------------


def test_estimate_embeddings_single_string() -> None:
    body = {"input": "hello world"}
    enc = _enc("text-embedding-3-small")
    n = estimate_prompt_tokens(body, "text-embedding-3-small")
    assert n == len(enc.encode("hello world"))


def test_estimate_embeddings_list_adds_per_row_overhead() -> None:
    # Two-input batch reserves the raw tokens for each string plus 1 overhead
    # token per row, so a batched request that the upstream delim-bills does
    # not under-reserve.
    body = {"input": ["hello", "world"]}
    enc = _enc("text-embedding-3-small")
    expected = len(enc.encode("hello")) + len(enc.encode("world")) + 2
    n = estimate_prompt_tokens(body, "text-embedding-3-small")
    assert n == expected


def test_estimate_embeddings_nested_list_of_strings() -> None:
    # Some upstreams accept list[list[str]] for batched segments; each outer
    # element still incurs the +1 overhead, inner pieces are encoded raw.
    body = {"input": [["hello", "world"], ["foo"]]}
    enc = _enc("text-embedding-3-small")
    expected = (
        len(enc.encode("hello"))
        + len(enc.encode("world"))
        + len(enc.encode("foo"))
        + 2  # two outer rows
    )
    n = estimate_prompt_tokens(body, "text-embedding-3-small")
    assert n == expected


# --- fallback / dispatch edge cases -----------------------------------------


def test_estimate_falls_back_to_cl100k_base_for_unknown_model() -> None:
    # An unrecognized model name must still produce a positive estimate via
    # the cl100k_base fallback (no KeyError); the result equals what we'd
    # compute by explicitly using cl100k_base.
    body = {"messages": [{"role": "user", "content": "hello"}]}
    n = estimate_prompt_tokens(body, "some-vendor/custom-model")
    fallback = tiktoken.get_encoding("cl100k_base")
    expected = 3 + len(fallback.encode("hello")) + len(fallback.encode("user")) + 3
    assert n == expected


def test_estimate_unknown_body_shape_returns_minimum_positive() -> None:
    # An unclassified body (neither ``messages`` nor ``input``) must NOT return
    # 0 — a 0-token reservation would let untyped bodies slip under the TPM
    # budget at unlimited concurrency in a 60s window (spec §3.4 guarantee).
    n = estimate_prompt_tokens({"unexpected": "field"}, "gpt-4o-mini")
    assert n >= 1


def test_estimate_chats_recognized_when_both_messages_and_input_present() -> None:
    # A malformed body that happens to carry both keys: ``messages`` is
    # checked first because chat bodies legitimately lack ``input``; the
    # reverse (a chat body with a stray ``input``) shouldn't pretend to be
    # embeddings.
    body = {"messages": [{"role": "user", "content": "hi"}], "input": "stray"}
    n = estimate_prompt_tokens(body, "gpt-4o-mini")
    enc = _enc("gpt-4o-mini")
    assert n == 3 + len(enc.encode("hi")) + len(enc.encode("user")) + 3
