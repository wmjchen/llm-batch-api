"""Transparent proxy for non-batch ``/v1/*`` (spec §1, §3; plan T15).

Exercises the catch-all proxy via httpx ASGI transport against a test app that
mounts only the proxy router (plus lightweight stub routes for the ordering
test).  Upstream is mocked with ``respx`` — no live API calls.  All FastAPI
dependencies are overridden and the provider registry + proxy client
singletons are installed directly so no ``.env`` / lifespan is touched.

Coverage spans the plan ACs:
  - ``POST /v1/chat/completions`` returns the upstream response verbatim
    (status, headers, body) including SSE streaming chunks;
  - the **provider key** is sent to the upstream, never the caller's bearer;
  - the ``provider/`` prefix is stripped from ``model`` before forwarding
    so the upstream receives the bare model name (e.g. ``gpt-4o-mini``);
  - non-sensitive caller headers (``Accept``, ``User-Agent``, etc.) are
    forwarded transparently (minus hop-by-hop / Authorization);
  - caller auth (T4) is still enforced (401 without a valid key);
  - a model missing the ``provider/`` prefix → 400 ``param=model``;
  - a missing / non-string ``model`` field → 400 ``param=model``;
  - an invalid JSON body → 400 ``param=body``;
  - ``/v1/batches`` and ``/v1/files`` routes are not shadowed by the
    catch-all (spec §4 route ordering);
  - upstream error responses are forwarded verbatim.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest_asyncio
import respx
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import SecretStr

from batch_llm_api.api.proxy import router as proxy_router
from batch_llm_api.api.proxy import set_proxy_client
from batch_llm_api.auth import get_authorized_keys
from batch_llm_api.errors import BatchAPIError
from batch_llm_api.providers import (
    KeyProfile,
    ProviderProfile,
    ProviderRegistry,
    set_registry,
)

VALID_KEYS: frozenset[str] = frozenset({"dev-key"})
AUTH = {"Authorization": "Bearer dev-key"}

_UPSTREAM_BASE = "https://api.openai.com/v1"
_UPSTREAM_CHAT = f"{_UPSTREAM_BASE}/chat/completions"
_UPSTREAM_EMBEDDINGS = f"{_UPSTREAM_BASE}/embeddings"

_PROVIDER_KEY = "sk-provider-secret"
_CALLER_KEY = "dev-key"


# ---------------------------------------------------------------------------
# App + fixtures
# ---------------------------------------------------------------------------


def _make_registry() -> ProviderRegistry:
    return ProviderRegistry(
        {
            "openai": ProviderProfile(
                name="openai",
                base_url=_UPSTREAM_BASE,
                keys=[
                    KeyProfile(
                        key_env="OPENAI_API_KEY",
                        rps=10.0,
                        tpm=1_000_000,
                        key=SecretStr(_PROVIDER_KEY),
                    )
                ],
            ),
        }
    )


def _make_app() -> FastAPI:
    """Mount the proxy router plus stub /v1/batches and /v1/files routes.

    The stubs are registered BEFORE the proxy router so the ordering test can
    prove the catch-all doesn't shadow dedicated routes (spec §4).
    """
    app = FastAPI()

    @app.api_route("/v1/batches", methods=["POST", "GET"])
    async def _batches_stub() -> dict[str, str]:
        return {"reached": "batches"}

    @app.api_route("/v1/batches/{batch_id}", methods=["GET"])
    async def _batch_detail_stub(batch_id: str) -> dict[str, str]:  # type: ignore[no-untyped-def]
        return {"reached": "batches", "id": batch_id}

    @app.api_route("/v1/files", methods=["GET"])
    async def _files_stub() -> dict[str, str]:
        return {"reached": "files"}

    # Catch-all proxy mounted LAST (mirrors main.py ordering).
    app.include_router(proxy_router)

    @app.exception_handler(BatchAPIError)
    async def _handle(_request, exc: BatchAPIError) -> JSONResponse:  # type: ignore[no-untyped-def]
        return JSONResponse(status_code=exc.status_code, content=exc.to_response())

    return app


@pytest_asyncio.fixture
async def app() -> AsyncIterator[FastAPI]:  # type: ignore[no-untyped-def]
    """Install singletons (registry + proxy client), yield the test app, tear down."""
    set_registry(_make_registry())
    # A real httpx.AsyncClient (no ASGI transport) — respx intercepts its
    # transport-level calls, so no live upstream is contacted.
    upstream_client = httpx.AsyncClient(timeout=httpx.Timeout(30.0))
    set_proxy_client(upstream_client)

    app = _make_app()
    app.dependency_overrides[get_authorized_keys] = lambda: VALID_KEYS
    try:
        yield app
    finally:
        app.dependency_overrides.clear()
        from batch_llm_api import providers as prov_mod

        prov_mod._registry = None
        from batch_llm_api.api import proxy as proxy_mod

        proxy_mod._proxy_client = None
        await upstream_client.aclose()


@pytest_asyncio.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:  # type: ignore[no-untyped-def]
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# ---------------------------------------------------------------------------
# Happy path: verbatim forwarding
# ---------------------------------------------------------------------------


@respx.mock
async def test_proxy_forwards_post_and_returns_verbatim(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """POST /v1/chat/completions → upstream status/headers/body returned verbatim."""
    upstream_body = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "choices": [{"message": {"role": "assistant", "content": "hi"}}],
    }
    respx.post(_UPSTREAM_CHAT).mock(
        return_value=httpx.Response(
            200,
            json=upstream_body,
            headers={"content-type": "application/json", "x-request-id": "req-abc"},
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        headers=AUTH,
    )

    assert resp.status_code == 200
    assert resp.json() == upstream_body
    assert resp.headers["x-request-id"] == "req-abc"
    assert resp.headers["content-type"] == "application/json"


@respx.mock
async def test_proxy_uses_provider_key_not_caller_key(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """The upstream Authorization header carries the provider key, not the caller's (spec §7)."""
    route = respx.post(_UPSTREAM_CHAT).mock(return_value=httpx.Response(200, json={"id": "ok"}))

    await client.post(
        "/v1/chat/completions",
        json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        # Caller sends their own bearer; the proxy must not forward it.
        headers={"Authorization": f"Bearer {_CALLER_KEY}"},
    )

    assert route.called
    upstream_auth = route.calls.last.request.headers.get("Authorization")
    assert upstream_auth == f"Bearer {_PROVIDER_KEY}"


@respx.mock
async def test_proxy_rewrites_model_to_upstream_model(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """The provider/ prefix is stripped from model before forwarding upstream.

    The upstream OpenAI-compatible API expects ``gpt-4o-mini``, not
    ``openai/gpt-4o-mini`` — the prefix is an internal routing convention.
    """
    route = respx.post(_UPSTREAM_CHAT).mock(return_value=httpx.Response(200, json={"id": "ok"}))

    await client.post(
        "/v1/chat/completions",
        json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        headers=AUTH,
    )

    assert route.called
    sent_body = json.loads(route.calls.last.request.content)
    assert sent_body["model"] == "gpt-4o-mini"


@respx.mock
async def test_proxy_rewrites_model_for_embeddings(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """Model prefix stripping works for embeddings too."""
    route = respx.post(_UPSTREAM_EMBEDDINGS).mock(
        return_value=httpx.Response(200, json={"data": []})
    )

    await client.post(
        "/v1/embeddings",
        json={"model": "openai/text-embedding-3-small", "input": "hello"},
        headers=AUTH,
    )

    assert route.called
    sent_body = json.loads(route.calls.last.request.content)
    assert sent_body["model"] == "text-embedding-3-small"


@respx.mock
async def test_proxy_forwards_caller_headers(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """Non-sensitive caller headers are forwarded to the upstream (transparent proxy)."""
    route = respx.post(_UPSTREAM_CHAT).mock(return_value=httpx.Response(200, json={"id": "ok"}))

    await client.post(
        "/v1/chat/completions",
        json={"model": "openai/gpt-4o-mini", "messages": []},
        headers={
            **AUTH,
            "X-Custom-Header": "custom-value",
            "Accept": "application/json",
            "User-Agent": "test-client/1.0",
        },
    )

    assert route.called
    sent_headers = route.calls.last.request.headers
    assert sent_headers.get("x-custom-header") == "custom-value"
    assert sent_headers.get("accept") == "application/json"
    assert sent_headers.get("user-agent") == "test-client/1.0"
    # Caller's Authorization must NOT be forwarded — only the provider key.
    assert sent_headers.get("authorization") == f"Bearer {_PROVIDER_KEY}"


@respx.mock
async def test_proxy_forwards_embeddings_endpoint(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """POST /v1/embeddings is also proxied (spec §1: chat + embeddings supported)."""
    respx.post(_UPSTREAM_EMBEDDINGS).mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"embedding": [0.1, 0.2], "index": 0, "object": "embedding"}]},
            headers={"content-type": "application/json"},
        )
    )

    resp = await client.post(
        "/v1/embeddings",
        json={"model": "openai/text-embedding-3-small", "input": "hello"},
        headers=AUTH,
    )

    assert resp.status_code == 200
    assert resp.json()["data"][0]["object"] == "embedding"


@respx.mock
async def test_proxy_forwards_query_params(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """Query parameters on the caller URL are forwarded to the upstream."""
    route = respx.post(url__regex=r"https://api\.openai\.com/v1/chat/completions.*").mock(
        return_value=httpx.Response(200, json={"id": "ok"})
    )

    await client.post(
        "/v1/chat/completions?foo=bar&baz=1",
        json={"model": "openai/gpt-4o-mini", "messages": []},
        headers=AUTH,
    )

    assert route.called
    request = route.calls.last.request
    assert request.url.params["foo"] == "bar"
    assert request.url.params["baz"] == "1"


# ---------------------------------------------------------------------------
# Streaming (SSE)
# ---------------------------------------------------------------------------


@respx.mock
async def test_proxy_streams_sse_response_verbatim(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """A streaming (SSE) upstream body is returned byte-for-byte."""
    sse_body = (
        b'data: {"id":"1","choices":[{"delta":{"content":"Hello"}}]}\n\n'
        b'data: {"id":"1","choices":[{"delta":{"content":" world"}}]}\n\n'
        b"data: [DONE]\n\n"
    )
    respx.post(_UPSTREAM_CHAT).mock(
        return_value=httpx.Response(
            200,
            content=sse_body,
            headers={"content-type": "text/event-stream"},
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "openai/gpt-4o-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
        headers=AUTH,
    )

    assert resp.status_code == 200
    assert resp.content == sse_body
    assert resp.headers["content-type"] == "text/event-stream"


# ---------------------------------------------------------------------------
# Auth enforcement
# ---------------------------------------------------------------------------


async def test_proxy_requires_auth(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """Missing Authorization → 401 (spec §5: all /v1/* routes require bearer)."""
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "openai/gpt-4o-mini", "messages": []},
    )
    assert resp.status_code == 401
    body = resp.json()
    assert body["error"]["type"] == "invalid_request_error"


async def test_proxy_rejects_wrong_key(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """Unknown bearer key → 401."""
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "openai/gpt-4o-mini", "messages": []},
        headers={"Authorization": "Bearer wrong-key"},
    )
    assert resp.status_code == 401


# ---------------------------------------------------------------------------
# Model resolution errors
# ---------------------------------------------------------------------------


@respx.mock
async def test_proxy_missing_slash_prefix_returns_400(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """Model without ``provider/`` prefix → 400 param=model (spec §3 step 2)."""
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        headers=AUTH,
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["param"] == "model"


async def test_proxy_missing_model_field_returns_400(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """Body without a ``model`` field → 400 param=model."""
    resp = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}]},
        headers=AUTH,
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["error"]["param"] == "model"
    assert body["error"]["code"] == "invalid_model"


async def test_proxy_empty_model_returns_400(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """Empty string model → 400 param=model."""
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "", "messages": []},
        headers=AUTH,
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["param"] == "model"


async def test_proxy_invalid_json_returns_400(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """Non-JSON body → 400 param=body."""
    resp = await client.post(
        "/v1/chat/completions",
        content=b"not json",
        headers={**AUTH, "Content-Type": "application/json"},
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["error"]["param"] == "body"
    assert body["error"]["code"] == "invalid_body"


async def test_proxy_non_object_json_returns_400(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """JSON array (not an object) → 400 param=body."""
    resp = await client.post(
        "/v1/chat/completions",
        content=b"[1, 2, 3]",
        headers={**AUTH, "Content-Type": "application/json"},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["param"] == "body"


# ---------------------------------------------------------------------------
# Upstream error passthrough
# ---------------------------------------------------------------------------


@respx.mock
async def test_proxy_forwards_upstream_error_verbatim(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """A 4xx upstream response is forwarded with its status and body intact."""
    upstream_error = {
        "error": {"message": "Rate limit reached", "type": "rate_limit_error", "code": None}
    }
    respx.post(_UPSTREAM_CHAT).mock(return_value=httpx.Response(429, json=upstream_error))

    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "openai/gpt-4o-mini", "messages": []},
        headers=AUTH,
    )
    assert resp.status_code == 429
    assert resp.json() == upstream_error


@respx.mock
async def test_proxy_forwards_5xx_verbatim(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """A 5xx upstream response is also forwarded verbatim."""
    respx.post(_UPSTREAM_CHAT).mock(
        return_value=httpx.Response(503, json={"error": {"message": "unavailable"}})
    )
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "openai/gpt-4o-mini", "messages": []},
        headers=AUTH,
    )
    assert resp.status_code == 503


# ---------------------------------------------------------------------------
# Route ordering: /v1/batches and /v1/files not shadowed
# ---------------------------------------------------------------------------


async def test_proxy_does_not_shadow_batches(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """POST /v1/batches reaches the dedicated router, not the catch-all proxy.

    If the proxy shadowed it, the response would be a 400 about a missing
    ``model`` field — instead the stub route returns its own body (spec §4).
    """
    resp = await client.post("/v1/batches", json={"not_a_model": True}, headers=AUTH)
    assert resp.status_code == 200
    assert resp.json() == {"reached": "batches"}


async def test_proxy_does_not_shadow_batches_detail(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """GET /v1/batches/{id} reaches the dedicated router."""
    resp = await client.get("/v1/batches/batch_abc", headers=AUTH)
    assert resp.status_code == 200
    assert resp.json() == {"reached": "batches", "id": "batch_abc"}


async def test_proxy_does_not_shadow_files(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """GET /v1/files reaches the dedicated router, not the catch-all."""
    resp = await client.get("/v1/files", headers=AUTH)
    assert resp.status_code == 200
    assert resp.json() == {"reached": "files"}


# ---------------------------------------------------------------------------
# Unknown provider
# ---------------------------------------------------------------------------


@respx.mock
async def test_proxy_unknown_provider_returns_400(client: httpx.AsyncClient) -> None:  # type: ignore[no-untyped-def]
    """A valid ``/`` prefix but unknown provider → 400 param=model."""
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "anthropic/claude-3", "messages": []},
        headers=AUTH,
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["error"]["param"] == "model"
    assert body["error"]["code"] == "invalid_model"
