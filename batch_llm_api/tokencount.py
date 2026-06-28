"""Pre-send prompt-token estimation for TPM budgeting (spec §6; plan T8).

The dispatcher **reserves** TPM budget *before* sending the upstream request,
using a tiktoken-based prompt estimate. Real usage arrives *after* the response
arrives (handled in ``limiters.py`` reconcile, which **replaces** the
reservation with ``usage.total_tokens`` if present, else keeps this estimate).

This module owns only the estimate — pure functions, no I/O, no clock — so it
unit-tests without any fixture. The estimate is intentionally conservative on
the framing tokens (the documented OpenAI chat-message recipe: ``3`` tokens of
role framing per message + a ``3``-token assistant primer) so the reservation
*over-counts* rather than *under-counts*: a too-large reservation paces the
batch slightly; a too-small reservation would silently over-run the upstream
``tpm`` budget, which spec §3 treats as a hard caller-visible guarantee.

Embeddings (``/v1/embeddings``) bodies carry ``input`` (a string or list of
strings) and no message framing; each input is counted raw, plus ``1`` token
per list element so a batched-embeddings request does not under-reserve.
"""

from __future__ import annotations

from typing import Any

import tiktoken


def _encoding_for(model: str) -> tiktoken.Encoding:
    """Resolve a tiktoken encoding for the upstream model, cl100k_base fallback.

    ``tiktoken.encoding_for_model`` raises ``KeyError`` for unknown model
    names (custom aliases, third-party OpenAI-compatible upstreams). The spec
    names tiktoken **only** as a *fallback* estimator, so cl100k_base is the
    right default: it covers every modern OpenAI family and the common
    OpenAI-compatible upstreams share its tokenizer family at worst approximation.
    """
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


# Documented OpenAI chat-message framing constants (openai-cookbook
# ``num_tokens_from_messages``), used for the modern gpt-4 / gpt-4o families.
# Older gpt-3.5-turbo-0301 used 4/-1; everything shipping today uses 3/-1.
_TOKENS_PER_MESSAGE = 3
_TOKENS_PER_NAME = 1
# The trailing ``<|start|>assistant<|message|>`` primer that the model expects
# before the response — the cookbook constant is ``3`` for every family we
# target.
_ASSISTANT_PRIMER = 3


def estimate_chat_tokens(messages: list[dict[str, Any]], enc: tiktoken.Encoding) -> int:
    """Count prompt tokens for a chat-completions ``messages`` array.

    Each message contributes ``_TOKENS_PER_MESSAGE`` framing tokens plus the
    encoded length of every string-valued field (``role``, ``content``,
    ``name``, ``tool_calls`` JSON-ified). ``name`` adds ``_TOKENS_PER_NAME``
    extra. A ``3``-token assistant primer is added once at the end.
    """
    total = 0
    for msg in messages:
        total += _TOKENS_PER_MESSAGE
        for key, value in msg.items():
            if value is None:
                continue
            if key == "name":
                total += _TOKENS_PER_NAME
            if isinstance(value, str):
                total += len(enc.encode(value))
            elif isinstance(value, (dict, list)):
                # tool_calls / function_call / structured content: encode the
                # JSON-serialized form so the framing contributes something
                # deterministic rather than zero.
                import json

                total += len(enc.encode(json.dumps(value, ensure_ascii=False)))
            # other scalar roles (int/bool) contribute ~0; ignore.
    total += _ASSISTANT_PRIMER
    return total


def estimate_embeddings_tokens(input_: Any, enc: tiktoken.Encoding) -> int:
    """Count prompt tokens for an embeddings ``input`` field.

    ``input`` is documented as either a string or a list of strings (the
    list form triggers batched embeddings). Each string is encoded; we add
    ``1`` per list element so a batched request reserves a small per-row
    overhead rather than zero, which would under-count on upstreams that
    separately bill the per-row delim.
    """
    if isinstance(input_, str):
        return len(enc.encode(input_))
    if isinstance(input_, list):
        total = 0
        per_row_overhead = 0
        for item in input_:
            if isinstance(item, str):
                total += len(enc.encode(item))
                per_row_overhead += 1
            elif isinstance(item, list):
                # nested list-of-strings (multi-input batch where each input
                # is itself tokenized as a list) — encode each piece.
                for piece in item:
                    if isinstance(piece, str):
                        total += len(enc.encode(piece))
                per_row_overhead += 1
        return total + per_row_overhead
    # Unknown shape (numbers, dicts): fall back to encoding the str() form so
    # we never return 0 and silently under-reserve.
    return len(enc.encode(str(input_)))


def estimate_prompt_tokens(body: dict[str, Any], upstream_model: str) -> int:
    """Estimate prompt (input) tokens for a single upstream request body.

    Dispatch uses the estimate as the **pre-send TPM reservation**. It routes
    on the request URL the caller put in the batch line (``/v1/chat/completions``
    vs ``/v1/embeddings``); the caller-visible ``method`` is the OpenAI batch
    convention (always ``POST`` for these two) and does not affect counting.

    Bodies we cannot classify fall back to ``1`` so the limiter is exercised
    rather than bypassed (a positive-but-tiny reservation is safer than ``0``
    — a 0-token reservation would let an unlimited number of untyped bodies
    slip under the TPM budget in a single 60s window).
    """
    enc = _encoding_for(upstream_model)

    # Chat completions: any body that carries ``messages``.
    messages = body.get("messages")
    if isinstance(messages, list):
        return estimate_chat_tokens(list(messages), enc)

    # Embeddings: any body that carries ``input``.
    if "input" in body:
        return estimate_embeddings_tokens(body["input"], enc)

    # Untyped / future endpoint: minimum reservation so the limiter is never
    # bypassed. The dispatcher reconciles with real usage post-response, so
    # the worst case here is a brief under-count that gets corrected.
    return 1


__all__ = ["estimate_prompt_tokens"]
