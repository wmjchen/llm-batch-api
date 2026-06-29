"""US-2: Batch dispatch under free-tier limits (spec §2; plan T16).

Given a provider profile set to ``rps=0.83``, a small batch completes without
ever exceeding that rate at the upstream.  The FakeClock makes inter-request
intervals deterministic — the RPS limiter's ``ceil(1000/rps)ms`` hold advances
logical time instantly while yielding to the event loop.

AC: observed upstream request rate ≤ rps; batch eventually reaches ``completed``;
``request_counts`` is accurate.
"""

from __future__ import annotations

import math

import httpx
import openai
import pytest
import respx

from batch_llm_api.limiters import LimiterRegistry, set_limiters
from batch_llm_api.providers import set_registry
from tests.e2e.conftest import (
    UPSTREAM_CHAT,
    FakeClock,
    make_jsonl,
    make_registry,
    upstream_chat_response,
    wait_for_terminal_status,
)

pytestmark = pytest.mark.asyncio

# rps=0.83 → min interval = ceil(1000/0.83) = 1205 ms
_RPS = 0.83
_MIN_INTERVAL_S = math.ceil(1000.0 / _RPS) / 1000.0


@respx.mock
async def test_rps_pacing_held(sdk_client: openai.AsyncOpenAI, clock: FakeClock) -> None:  # type: ignore[no-untyped-def]
    """Upstream calls are spaced ≥ ceil(1/rps*1000)ms apart (spec §6)."""
    # Override the default high-rps registry with the free-tier profile.
    set_registry(make_registry(rps=_RPS, tpm=1_000_000))
    set_limiters(LimiterRegistry(clock))

    timestamps: list = []

    def _record(request: httpx.Request) -> httpx.Response:
        timestamps.append(clock.now())
        return httpx.Response(200, json=upstream_chat_response())

    respx.post(UPSTREAM_CHAT).mock(side_effect=_record)

    file_obj = await sdk_client.files.create(
        file=("input.jsonl", make_jsonl(3), "application/octet-stream"),
        purpose="batch",
    )
    batch = await sdk_client.batches.create(
        input_file_id=file_obj.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )

    batch = await wait_for_terminal_status(sdk_client, batch.id)
    assert batch.status == "completed"
    assert batch.request_counts.total == 3
    assert batch.request_counts.completed == 3
    assert len(timestamps) == 3

    # Verify inter-request intervals respect the RPS minimum.
    for i in range(1, len(timestamps)):
        delta = (timestamps[i] - timestamps[i - 1]).total_seconds()
        assert delta >= _MIN_INTERVAL_S - 0.001, (
            f"Inter-request interval {delta:.3f}s < minimum {_MIN_INTERVAL_S:.3f}s"
        )
