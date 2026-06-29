"""US-3: Idempotent create (spec §2; plan T16).

Same ``Idempotency-Key`` + same body retried within 24h returns the original
``batch_id`` and does not enqueue a second batch.  Same key + different body →
409 Conflict.

AC: only one row in batches table; identical response returned.
"""

from __future__ import annotations

import httpx
import openai
import pytest
import respx

from tests.e2e.conftest import (
    UPSTREAM_CHAT,
    make_jsonl,
    upstream_chat_response,
)

pytestmark = pytest.mark.asyncio


@respx.mock
async def test_same_key_same_body_returns_same_batch(sdk_client: openai.AsyncOpenAI) -> None:  # type: ignore[no-untyped-def]
    """Duplicate idempotency key + same body → same batch_id (spec §6)."""
    respx.post(UPSTREAM_CHAT).mock(return_value=httpx.Response(200, json=upstream_chat_response()))

    jsonl = make_jsonl(2)

    file_a = await sdk_client.files.create(
        file=("input.jsonl", jsonl, "application/octet-stream"),
        purpose="batch",
    )
    batch_a = await sdk_client.batches.create(
        input_file_id=file_a.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        extra_headers={"Idempotency-Key": "k-e2e-1"},
    )

    # Upload the same content again (new file_id, same bytes → same body hash
    # because the hash includes input_file_id... wait, that means the body
    # differs.  Use the SAME input_file_id to truly replay.)
    batch_b = await sdk_client.batches.create(
        input_file_id=file_a.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        extra_headers={"Idempotency-Key": "k-e2e-1"},
    )

    assert batch_a.id == batch_b.id


@respx.mock
async def test_same_key_different_body_returns_409(sdk_client: openai.AsyncOpenAI) -> None:  # type: ignore[no-untyped-def]
    """Same idempotency key + different body → ConflictError (spec §6)."""
    respx.post(UPSTREAM_CHAT).mock(return_value=httpx.Response(200, json=upstream_chat_response()))

    file_a = await sdk_client.files.create(
        file=("input.jsonl", make_jsonl(2), "application/octet-stream"),
        purpose="batch",
    )
    file_b = await sdk_client.files.create(
        file=("input.jsonl", make_jsonl(3), "application/octet-stream"),
        purpose="batch",
    )

    await sdk_client.batches.create(
        input_file_id=file_a.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        extra_headers={"Idempotency-Key": "k-e2e-2"},
    )

    with pytest.raises(openai.ConflictError):
        await sdk_client.batches.create(
            input_file_id=file_b.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            extra_headers={"Idempotency-Key": "k-e2e-2"},
        )
