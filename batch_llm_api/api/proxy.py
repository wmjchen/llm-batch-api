"""Transparent proxy for non-batch ``/v1/*`` requests (spec §1, §3; plan T15).

Catch-all mounted **after** ``/v1/batches`` and ``/v1/files`` (spec §4 route
ordering) so those dedicated routers are never shadowed by the prefix match.
The proxy resolves the upstream provider from the request body's ``model``
field (reusing T5 resolution — the ``provider/model`` prefix split), rewrites
the ``model`` field to the bare upstream model name (stripping the
``provider/`` prefix so the upstream sees ``gpt-4o-mini`` not
``openai/gpt-4o-mini``), forwards the request with the **provider key**
(never the caller's bearer — spec §7: "the transparent proxy authenticates to
the upstream using a provider key, not the caller's bearer"), and streams the
upstream status / headers / body back verbatim.  No rate limiting is applied
(spec §3 proxy: "no rate limiting").

Caller auth (T4) is enforced at the router level via ``require_api_key``; the
caller's ``Authorization`` header is never forwarded — the upstream sees only
the provider key.  All other caller headers ARE forwarded (minus hop-by-hop
per RFC 7230 §6.1) so the proxy is transparent to upstream features that
depend on headers like ``Accept`` or ``User-Agent``.

The proxy is stateless: no DB, no state machine, no token counting.  The
request body is buffered (not streamed) because provider resolution requires
parsing the ``model`` field from the JSON body; the response is streamed
chunk-by-chunk.  For the chat/embeddings payloads this proxy handles (small
request bodies), the buffering trade-off is acceptable; large uploads go
through ``/v1/files`` instead.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import structlog
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from batch_llm_api.auth import require_api_key
from batch_llm_api.errors import InternalServerError
from batch_llm_api.providers import get_registry

log = structlog.get_logger(__name__)

# Hop-by-hop / transport headers stripped from the forwarded response.  httpx
# already decodes ``content-encoding`` for ``aiter_bytes()``, and
# ``StreamingResponse`` manages its own ``transfer-encoding`` /
# ``content-length`` — forwarding these verbatim would double-encode or
# mislead the client about the body length.
_HOP_BY_HOP: frozenset[str] = frozenset(
    {
        "content-encoding",
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
    }
)

# Headers stripped from the forwarded REQUEST: the caller's Authorization
# (replaced with the provider key — spec §7), hop-by-hop headers (RFC 7230
# §6.1), and Host / Content-Length which httpx recomputes from the upstream
# URL and the rewritten body respectively.
_REQUEST_STRIP: frozenset[str] = _HOP_BY_HOP | frozenset(
    {
        "authorization",
        "host",
    }
)

router = APIRouter(
    prefix="/v1",
    tags=["proxy"],
    dependencies=[Depends(require_api_key)],
)

# Module-level singleton for the upstream httpx client, mirroring the
# ``get_registry`` / ``get_limiters`` pattern so tests swap it via direct
# assignment rather than a FastAPI dependency hop.  Owned by ``main.py`` lifespan.
_proxy_client: httpx.AsyncClient | None = None


def set_proxy_client(client: httpx.AsyncClient) -> None:
    global _proxy_client
    _proxy_client = client


def get_proxy_client() -> httpx.AsyncClient:
    if _proxy_client is None:
        raise RuntimeError("proxy client not initialized; call set_proxy_client() at startup")
    return _proxy_client


@router.api_route("/{path:path}", methods=["POST"])
async def proxy(request: Request) -> StreamingResponse:
    """Forward a non-batch ``/v1/*`` POST to the resolved upstream (spec §3 proxy).

    Reads the body once to extract ``model`` for provider resolution, rewrites
    ``model`` to the bare upstream model name (stripping the ``provider/``
    prefix), then forwards the re-serialized body and streams the response
    back verbatim.  The caller's ``Authorization`` is stripped; the upstream
    sees only the provider key.  All other caller headers are forwarded
    (minus hop-by-hop) so the proxy is transparent to upstream features that
    depend on headers like ``Accept`` or ``User-Agent``.
    """
    body_bytes = await request.body()
    body = _extract_body(body_bytes)

    model = body["model"]
    assert isinstance(model, str)  # _extract_body guarantees this
    resolved = get_registry().resolve(model)

    # Strip the provider/ prefix: the upstream expects the bare model name
    # (e.g. "gpt-4o-mini", not "openai/gpt-4o-mini").
    body["model"] = resolved.upstream_model
    forwarded_body = json.dumps(body).encode("utf-8")

    # Mirror the dispatcher's URL idiom (dispatch/dispatch.py:115): copy_with
    # replaces base_url's path so /v1 isn't duplicated.
    url = str(httpx.URL(resolved.base_url).copy_with(path=request.url.path))

    # Forward all caller headers except sensitive/hop-by-hop ones; replace
    # the caller's Authorization with the provider key (spec §7).
    headers: dict[str, str] = {}
    for k, v in request.headers.items():
        if k.lower() not in _REQUEST_STRIP:
            headers[k] = v
    headers["Authorization"] = f"Bearer {resolved.key.get_secret_value()}"
    # Ensure Content-Type is present (httpx won't default it for raw bytes).
    if not any(k.lower() == "content-type" for k in headers):
        headers["Content-Type"] = "application/json"

    client = get_proxy_client()
    req = client.build_request(
        "POST",
        url,
        content=forwarded_body,
        headers=headers,
        params=request.query_params,
    )

    try:
        upstream = await client.send(req, stream=True)
    except httpx.HTTPError as exc:
        log.warning("proxy.upstream_error", error=str(exc))
        raise InternalServerError("Failed to reach upstream provider.") from exc

    response_headers: dict[str, str] = {
        k: v for k, v in upstream.headers.items() if k.lower() not in _HOP_BY_HOP
    }

    async def stream_body() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await upstream.aclose()

    return StreamingResponse(
        stream_body(),
        status_code=upstream.status_code,
        headers=response_headers,
    )


def _extract_body(body_bytes: bytes) -> dict[str, Any]:
    """Parse the request body and return it as a validated dict.

    Raises ``BadRequestError`` (``param=body``) for invalid JSON or non-object
    bodies, and ``BadRequestError`` (``param=model``) when the ``model`` field
    is missing or non-string.  The provider-prefix validation
    (``provider/model``) is delegated to ``ProviderRegistry.resolve``
    downstream.
    """
    from batch_llm_api.errors import BadRequestError

    try:
        body: Any = json.loads(body_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise BadRequestError(
            "Request body must be valid JSON.",
            param="body",
            code="invalid_body",
        ) from exc

    if not isinstance(body, dict):
        raise BadRequestError(
            "Request body must be a JSON object.",
            param="body",
            code="invalid_body",
        )

    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise BadRequestError(
            "Request body must include a non-empty 'model' field.",
            param="model",
            code="invalid_model",
        )
    return body


__all__ = ["get_proxy_client", "router", "set_proxy_client"]
