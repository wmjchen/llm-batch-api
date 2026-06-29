"""US-1: Drop-in SDK compatibility (spec §2; plan T16).

A developer changes only ``base_url`` in an OpenAI SDK client to point at this
service.  This module exercises the full batch lifecycle end-to-end through the
official ``openai`` SDK (v2.44+) wired via ASGI transport:

  - Upload a JSONL input file via ``client.files.create``.
  - Create a batch via ``client.batches.create``.
  - Poll ``client.batches.retrieve`` until ``completed``.
  - Download and parse the output JSONL via ``client.files.content``.
  - Verify ``request_counts`` accuracy.
  - List batches and retrieve a non-existent batch (404 shape).
  - Cancel an in-progress batch.

If any response shape is wrong, the SDK's pydantic validation raises — this is
the "byte-compatibility" proof AC from spec §2 US-1.
"""

from __future__ import annotations

import json

import httpx
import openai
import pytest
import respx

from tests.e2e.conftest import (
    UPSTREAM_CHAT,
    make_jsonl,
    upstream_chat_response,
    wait_for_terminal_status,
)

pytestmark = pytest.mark.asyncio


@respx.mock
async def test_full_batch_lifecycle(sdk_client: openai.AsyncOpenAI) -> None:  # type: ignore[no-untyped-def]
    """Upload → create → poll → download output → verify request_counts."""
    respx.post(UPSTREAM_CHAT).mock(
        return_value=httpx.Response(200, json=upstream_chat_response("e2e result"))
    )

    # --- upload input file ---
    file_obj = await sdk_client.files.create(
        file=("input.jsonl", make_jsonl(3), "application/octet-stream"),
        purpose="batch",
    )
    assert file_obj.id.startswith("file_")
    assert file_obj.purpose == "batch"

    # --- create batch ---
    batch = await sdk_client.batches.create(
        input_file_id=file_obj.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    assert batch.id.startswith("batch_")
    assert batch.status in ("validating", "in_progress")
    assert batch.input_file_id == file_obj.id
    assert batch.endpoint == "/v1/chat/completions"
    assert batch.completion_window == "24h"
    assert batch.request_counts.total == 0

    # --- wait for completion ---
    batch = await wait_for_terminal_status(sdk_client, batch.id)
    assert batch.status == "completed"
    assert batch.output_file_id is not None
    assert batch.request_counts.total == 3
    assert batch.request_counts.completed == 3
    assert batch.request_counts.failed == 0

    # --- download and parse output ---
    content = await sdk_client.files.content(batch.output_file_id)
    output_lines = [json.loads(line) for line in content.text.strip().split("\n") if line]
    assert len(output_lines) == 3
    custom_ids = {line["custom_id"] for line in output_lines}
    assert custom_ids == {"request-0", "request-1", "request-2"}
    for line in output_lines:
        assert line["response"]["status_code"] == 200
        assert line["error"] is None


@respx.mock
async def test_list_batches(sdk_client: openai.AsyncOpenAI) -> None:  # type: ignore[no-untyped-def]
    """``client.batches.list()`` returns OpenAI-shaped cursor page."""
    respx.post(UPSTREAM_CHAT).mock(return_value=httpx.Response(200, json=upstream_chat_response()))

    # Create two batches so the list has data.
    ids: list[str] = []
    for _ in range(2):
        file_obj = await sdk_client.files.create(
            file=("input.jsonl", make_jsonl(1), "application/octet-stream"),
            purpose="batch",
        )
        batch = await sdk_client.batches.create(
            input_file_id=file_obj.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
        )
        ids.append(batch.id)

    page = await sdk_client.batches.list(limit=10)
    assert page.has_more is False
    page_ids = {b.id for b in page.data}
    assert set(ids).issubset(page_ids)


@respx.mock
async def test_cancel_batch(sdk_client: openai.AsyncOpenAI) -> None:  # type: ignore[no-untyped-def]
    """``client.batches.cancel()`` reaches ``cancelled``."""
    respx.post(UPSTREAM_CHAT).mock(return_value=httpx.Response(200, json=upstream_chat_response()))

    file_obj = await sdk_client.files.create(
        file=("input.jsonl", make_jsonl(2), "application/octet-stream"),
        purpose="batch",
    )
    batch = await sdk_client.batches.create(
        input_file_id=file_obj.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )

    # Wait for the worker to pick up the batch (validating -> in_progress),
    # then cancel.  The FakeClock yields on each poll so the worker gets a
    # chance to run.
    import asyncio

    for _ in range(500):
        retrieved = await sdk_client.batches.retrieve(batch.id)
        if retrieved.status == "in_progress":
            break
        if retrieved.status in ("completed", "failed", "cancelled", "expired"):
            # Batch already reached terminal status before we could cancel.
            assert retrieved.status == "completed"
            return
        await asyncio.sleep(0)
    else:
        raise AssertionError(f"Batch never left validating status: {retrieved.status}")

    # Cancel is only legal on in_progress; if 409 (already done), verify
    # the terminal status is acceptable.
    try:
        batch = await sdk_client.batches.cancel(batch.id)
    except openai.ConflictError:
        batch = await sdk_client.batches.retrieve(batch.id)

    assert batch.status in ("cancelled", "completed")


async def test_retrieve_nonexistent_batch_raises_404(sdk_client: openai.AsyncOpenAI) -> None:  # type: ignore[no-untyped-def]
    """Retrieving a non-existent batch raises ``NotFoundError`` (spec §5)."""
    with pytest.raises(openai.NotFoundError):
        await sdk_client.batches.retrieve("batch_nonexistent")
