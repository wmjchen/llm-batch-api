"""US-4: Transparent proxy (spec §2; plan T16).

``POST /v1/chat/completions`` (non-batch) is forwarded to the upstream resolved
by model prefix.  The SDK's ``chat.completions.create`` call goes through the
proxy router, which strips the ``provider/`` prefix, forwards with the provider
key, and returns the upstream response verbatim.

AC: response is the upstream response verbatim; no rate limiter applied.
"""

from __future__ import annotations

import httpx
import openai
import pytest
import respx

from tests.e2e.conftest import (
    UPSTREAM_CHAT,
    FakeClock,
    upstream_chat_response,
)

pytestmark = pytest.mark.asyncio


@respx.mock
async def test_proxy_chat_completion(sdk_client: openai.AsyncOpenAI) -> None:  # type: ignore[no-untyped-def]
    """SDK ``chat.completions.create`` round-trips through the proxy verbatim."""
    upstream_body = upstream_chat_response("proxied hello")
    respx.post(UPSTREAM_CHAT).mock(return_value=httpx.Response(200, json=upstream_body))

    completion = await sdk_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
    )

    assert completion.id == "chatcmpl-e2e-test"
    assert completion.choices[0].message.content == "proxied hello"
    assert completion.usage is not None
    assert completion.usage.total_tokens == 8


@respx.mock
async def test_proxy_no_rate_limiting(sdk_client: openai.AsyncOpenAI, clock: FakeClock) -> None:  # type: ignore[no-untyped-def]
    """The proxy applies no RPS/TPM limiter — responses are immediate."""
    respx.post(UPSTREAM_CHAT).mock(return_value=httpx.Response(200, json=upstream_chat_response()))

    await sdk_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
    )

    # The proxy path never calls clock.sleep — only the dispatcher does.
    # With the FakeClock, no RPS pacing means no time advancement.
    assert clock.slept == [], f"Proxy should not pace, but clock.slept={clock.slept}"


@respx.mock
async def test_proxy_forwards_upstream_error(sdk_client: openai.AsyncOpenAI) -> None:  # type: ignore[no-untyped-def]
    """A 429 upstream response is surfaced to the SDK as a RateLimitError."""
    respx.post(UPSTREAM_CHAT).mock(
        return_value=httpx.Response(
            429,
            json={"error": {"message": "rate limited", "type": "rate_limit_error"}},
        )
    )

    with pytest.raises(openai.RateLimitError):
        await sdk_client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
        )
