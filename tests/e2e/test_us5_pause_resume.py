"""US-5: Pause and resume on budget exhaustion (spec §2; plan T16).

When upstream returns 429 for token-limit reasons, the batch enters paused
state and resumes once the window recovers.

AC: batch status does not go to ``failed``; resumes dispatch within 5 minutes;
previously-completed lines are not re-sent.

Two scenarios:
  - **429 retry-then-success**: upstream returns 429 twice then 200 -- the
    dispatcher's exponential backoff handles it without pausing.
  - **429 exhausts retries -> pause -> resume**: all 11 retry attempts return
    429 -> batch pauses (``paused_until = now+60s``) -> worker's poll loop
    advances the FakeClock past the pause -> dispatch resumes -> upstream
    returns 200 -> batch completes.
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
    wait_for_terminal_status,
)

pytestmark = pytest.mark.asyncio

# Number of retry attempts before the dispatcher pauses (len(_RETRY_DELAYS)+1
# total sends = 11).
_RETRIES = 10


def _rate_limited() -> httpx.Response:
    return httpx.Response(
        429,
        headers={"Retry-After": "1"},
        json={"error": {"message": "rate limited", "type": "rate_limit_error"}},
    )


def _success(content: str = "ok") -> httpx.Response:
    return httpx.Response(200, json=upstream_chat_response(content))


@respx.mock
async def test_429_retry_then_success(sdk_client: openai.AsyncOpenAI) -> None:  # type: ignore[no-untyped-def]
    """429 twice, then 200 -- backoff handles it without pausing."""
    call_count = 0

    def _respond(request: httpx.Request) -> httpx.Response:  # type: ignore[no-untyped-def]
        nonlocal call_count
        call_count += 1
        if call_count <= 2:
            return _rate_limited()
        return _success("after retry")

    respx.post(UPSTREAM_CHAT).mock(side_effect=_respond)

    file_obj = await sdk_client.files.create(
        file=("input.jsonl", make_jsonl(1), "application/octet-stream"),
        purpose="batch",
    )
    batch = await sdk_client.batches.create(
        input_file_id=file_obj.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )

    batch = await wait_for_terminal_status(sdk_client, batch.id)
    assert batch.status == "completed"
    assert batch.request_counts.completed == 1


@respx.mock
async def test_429_exhausts_retries_then_pause_then_resume(  # type: ignore[no-untyped-def]
    sdk_client: openai.AsyncOpenAI,
) -> None:
    """All retries return 429 -> pause -> resume -> 200 -> completed (spec §6).

    The dispatcher sends ``len(_RETRY_DELAYS) + 1 = 11`` requests before
    pausing.  After the pause, the worker's poll loop advances the FakeClock
    past ``paused_until`` (~60s of logical time).  On resume, the dispatch
    starts fresh and the upstream returns 200.
    """
    call_count = 0

    def _respond(request: httpx.Request) -> httpx.Response:  # type: ignore[no-untyped-def]
        nonlocal call_count
        call_count += 1
        if call_count <= _RETRIES + 1:
            return _rate_limited()
        return _success("resumed")

    route = respx.post(UPSTREAM_CHAT).mock(side_effect=_respond)

    file_obj = await sdk_client.files.create(
        file=("input.jsonl", make_jsonl(1), "application/octet-stream"),
        purpose="batch",
    )
    batch = await sdk_client.batches.create(
        input_file_id=file_obj.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )

    batch = await wait_for_terminal_status(sdk_client, batch.id)
    assert batch.status == "completed", f"Expected completed, got {batch.status}"
    assert batch.request_counts.total == 1
    assert batch.request_counts.completed == 1
    assert batch.request_counts.failed == 0

    # 11 during first attempt (all 429 -> pause), then 1 on resume (200).
    assert route.call_count == _RETRIES + 2


@respx.mock
async def test_completed_line_not_resent_after_pause(sdk_client: openai.AsyncOpenAI) -> None:  # type: ignore[no-untyped-def]
    """Previously-completed lines are not re-dispatched after a pause.

    A 2-line batch where line 0 succeeds immediately and line 1 hits 429
    until retries exhaust -> pause.  After resume, line 1 succeeds.  Line 0
    must have been sent exactly once (not re-sent after the pause).
    """
    line_0_calls = 0
    line_1_calls = 0

    def _respond(request: httpx.Request) -> httpx.Response:  # type: ignore[no-untyped-def]
        nonlocal line_0_calls, line_1_calls
        body = request.read()
        if b"hello 0" in body:
            line_0_calls += 1
            return _success("line 0 ok")
        line_1_calls += 1
        if line_1_calls <= _RETRIES + 1:
            return _rate_limited()
        return _success("line 1 ok")

    route = respx.post(UPSTREAM_CHAT).mock(side_effect=_respond)

    file_obj = await sdk_client.files.create(
        file=("input.jsonl", make_jsonl(2), "application/octet-stream"),
        purpose="batch",
    )
    batch = await sdk_client.batches.create(
        input_file_id=file_obj.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )

    batch = await wait_for_terminal_status(sdk_client, batch.id)
    assert batch.status == "completed"
    assert batch.request_counts.total == 2
    assert batch.request_counts.completed == 2

    # Line 0 was sent exactly once (never re-dispatched after completing).
    assert line_0_calls == 1, f"Line 0 was sent {line_0_calls} times (expected 1)"
    # Line 1 was sent 12 times (11 during first attempt + 1 on resume).
    assert line_1_calls == _RETRIES + 2
    assert route.call_count == 1 + (_RETRIES + 2)
