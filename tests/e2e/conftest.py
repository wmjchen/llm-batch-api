"""Shared fixtures for the e2e SDK compatibility suite (plan T16).

Wires the official ``openai`` SDK to the full FastAPI app via ASGI transport,
with real Postgres + tmp-storage + respx-mocked upstream.  The worker and
scheduler run as background asyncio tasks so batches are dispatched organically
through the poll loop — the same path production uses.

Architecture::

    AsyncOpenAI SDK --(httpx ASGI)--> FastAPI app
      /v1/batches -> DB -> Worker --(httpx)--> upstream (respx)
      /v1/files
      /v1/* proxy --(httpx)--> upstream (respx)

respx intercepts the worker's / proxy's real ``httpx.AsyncClient`` calls to
``https://api.openai.com/v1/...``.  The SDK's ASGI client requests to
``http://test/v1/...`` are **not** matched by any respx route and pass through
to the ASGI transport (proven by tests/api/test_proxy.py).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import openai
import pytest_asyncio
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from batch_llm_api.api.batches import router as batches_router
from batch_llm_api.api.files import router as files_router
from batch_llm_api.api.health import router as health_router
from batch_llm_api.api.proxy import router as proxy_router
from batch_llm_api.api.proxy import set_proxy_client
from batch_llm_api.auth import get_authorized_keys
from batch_llm_api.db import get_db_session
from batch_llm_api.dispatch.scheduler import Scheduler
from batch_llm_api.dispatch.worker import Worker
from batch_llm_api.errors import BatchAPIError
from batch_llm_api.limiters import LimiterRegistry, set_limiters
from batch_llm_api.providers import (
    KeyProfile,
    ProviderProfile,
    ProviderRegistry,
    set_registry,
)
from batch_llm_api.storage import Storage, StorageLimits, get_storage

VALID_KEYS: frozenset[str] = frozenset({"dev-key"})

_UPSTREAM_BASE = "https://api.openai.com/v1"
UPSTREAM_CHAT = f"{_UPSTREAM_BASE}/chat/completions"
UPSTREAM_EMBEDDINGS = f"{_UPSTREAM_BASE}/embeddings"


# ---------------------------------------------------------------------------
# FakeClock — advances logical time AND yields to the event loop
# ---------------------------------------------------------------------------


class FakeClock:
    """Deterministic clock that yields to the event loop on every sleep.

    Unlike the FakeClock in dispatch unit tests (which advances logical time
    without yielding), this one calls ``await asyncio.sleep(0)`` so the
    worker's poll loop cooperatively yields control back to the test coroutine.
    Without the yield, the worker's ``while self._running`` loop would spin
    without giving the test a chance to poll ``retrieve()``.
    """

    def __init__(self, start: datetime | None = None) -> None:
        self._now: datetime = start if start is not None else datetime(2026, 1, 1, tzinfo=UTC)
        self.slept: list[float] = []

    def now(self) -> datetime:
        return self._now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        if seconds > 0:
            self._now += timedelta(seconds=seconds)
        # Yield to the event loop so other tasks (the worker) get to run.
        await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# Provider registry factory
# ---------------------------------------------------------------------------


def make_registry(*, rps: float = 100.0, tpm: int = 1_000_000) -> ProviderRegistry:
    """Build a single-provider registry pointing at the mock upstream.

    Defaults to high rps/tpm so rate limiting doesn't interfere unless a test
    explicitly overrides via ``set_registry`` + ``set_limiters``.
    """
    return ProviderRegistry(
        {
            "openai": ProviderProfile(
                name="openai",
                base_url=_UPSTREAM_BASE,
                keys=[
                    KeyProfile(
                        key_env="OPENAI_API_KEY",
                        rps=rps,
                        tpm=tpm,
                        key=SecretStr("sk-test-provider-key"),
                    )
                ],
            ),
        }
    )


# ---------------------------------------------------------------------------
# Upstream mock response helpers
# ---------------------------------------------------------------------------


def upstream_chat_response(content: str = "ok") -> dict:
    """A valid OpenAI chat completion response body for respx mocks."""
    return {
        "id": "chatcmpl-e2e-test",
        "object": "chat.completion",
        "created": 1718000000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }


# ---------------------------------------------------------------------------
# JSONL input helper
# ---------------------------------------------------------------------------


def make_jsonl(lines: int = 2) -> bytes:
    """Build a small batch input JSONL with ``openai/gpt-4o-mini`` lines."""
    rows = []
    for i in range(lines):
        rows.append(
            json.dumps(
                {
                    "custom_id": f"request-{i}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "openai/gpt-4o-mini",
                        "messages": [{"role": "user", "content": f"hello {i}"}],
                    },
                }
            )
        )
    return "\n".join(rows).encode("utf-8")


# ---------------------------------------------------------------------------
# wait_for_terminal_status — polls retrieve until the batch terminates
# ---------------------------------------------------------------------------


async def wait_for_terminal_status(
    client: openai.AsyncOpenAI,
    batch_id: str,
    *,
    max_iterations: int = 50_000,
) -> openai.types.batch.Batch:
    """Poll ``retrieve`` until the batch reaches a terminal status.

    Yields to the event loop on each iteration so the background worker task
    can make progress.  Fails fast if the batch never terminates.
    """
    terminal = {"completed", "failed", "cancelled", "expired"}
    for _ in range(max_iterations):
        batch = await client.batches.retrieve(batch_id)
        if batch.status in terminal:
            return batch
        await asyncio.sleep(0)
    raise AssertionError(
        f"Batch {batch_id} did not reach terminal status within {max_iterations} iterations"
    )


# ---------------------------------------------------------------------------
# Fixture ordering
#
# engine (session, root conftest) → maker → _truncate → clock/storage → app → sdk_client
# -------------------------------------------------------------------------


@pytest_asyncio.fixture
async def maker(engine) -> async_sessionmaker[AsyncSession]:  # type: ignore[no-untyped-def]
    return async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


@pytest_asyncio.fixture
async def _truncate(maker) -> AsyncIterator[None]:  # type: ignore[no-untyped-def]
    async with maker() as s:
        await s.execute(
            text("TRUNCATE batch_lines, batches, files, idempotency RESTART IDENTITY CASCADE")
        )
        await s.commit()
    yield


@pytest_asyncio.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest_asyncio.fixture
async def storage(tmp_path: Path) -> Storage:
    s = Storage(
        tmp_path / "storage",
        StorageLimits(max_bytes=10 * 1024 * 1024, max_lines=50_000),
    )
    await s.ensure_dirs()
    return s


@pytest_asyncio.fixture
async def app(  # type: ignore[no-untyped-def]
    maker,
    _truncate: None,
    storage: Storage,
    clock: FakeClock,
) -> AsyncIterator[FastAPI]:
    """Full app with all routers + worker + scheduler as background tasks."""
    set_registry(make_registry())
    set_limiters(LimiterRegistry(clock))

    app = FastAPI()
    app.include_router(health_router)
    # Mount batches and files BEFORE the catch-all proxy (spec §4 route ordering).
    app.include_router(batches_router)
    app.include_router(files_router)
    app.include_router(proxy_router)

    @app.exception_handler(BatchAPIError)
    async def _handle(_request, exc: BatchAPIError):  # type: ignore[no-untyped-def]
        return JSONResponse(status_code=exc.status_code, content=exc.to_response())

    # Override FastAPI dependencies so the app uses the test engine / storage / keys.
    async def _db() -> AsyncIterator[AsyncSession]:
        async with maker() as s:
            yield s

    app.dependency_overrides[get_db_session] = _db
    app.dependency_overrides[get_authorized_keys] = lambda: VALID_KEYS
    app.dependency_overrides[get_storage] = lambda: storage

    # Proxy upstream client — real httpx so respx intercepts it.
    proxy_client = httpx.AsyncClient(timeout=httpx.Timeout(30.0))
    set_proxy_client(proxy_client)

    # Worker — runs as a background task; dispatches batches organically.
    worker_client = httpx.AsyncClient(timeout=httpx.Timeout(30.0))
    worker = Worker(
        client=worker_client,
        clock=clock,
        storage=storage,
        session_maker=maker,
    )
    scheduler = Scheduler(clock=clock, storage=storage, session_maker=maker)

    # Startup scan before the worker starts (mirrors main.py lifespan ordering).
    await scheduler.startup_scan()

    worker_task = asyncio.create_task(worker.run(), name="e2e-worker")
    sweep_task = asyncio.create_task(scheduler.run(), name="e2e-scheduler")

    try:
        yield app
    finally:
        await worker.stop()
        await scheduler.stop()
        await proxy_client.aclose()
        await worker_client.aclose()
        worker_task.cancel()
        sweep_task.cancel()
        with suppress(asyncio.CancelledError):
            await worker_task
        with suppress(asyncio.CancelledError):
            await sweep_task

        # Clean up singletons so other test modules don't observe them.
        from batch_llm_api import providers as prov_mod

        prov_mod._registry = None
        from batch_llm_api import limiters as lim_mod

        lim_mod._limiters = None
        from batch_llm_api.api import proxy as proxy_mod

        proxy_mod._proxy_client = None


@pytest_asyncio.fixture
async def sdk_client(app: FastAPI) -> AsyncIterator[openai.AsyncOpenAI]:  # type: ignore[no-untyped-def]
    """The official ``openai`` SDK wired to the app via ASGI transport."""
    transport = httpx.ASGITransport(app=app)
    http_client = httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
        timeout=httpx.Timeout(30.0),
    )
    client = openai.AsyncOpenAI(
        api_key="dev-key",
        base_url="http://test/v1",
        http_client=http_client,
        max_retries=0,
    )
    try:
        yield client
    finally:
        await http_client.aclose()


# Re-export helper types/functions so test files can import from conftest.
__all__ = [
    "UPSTREAM_CHAT",
    "UPSTREAM_EMBEDDINGS",
    "FakeClock",
    "make_jsonl",
    "make_registry",
    "upstream_chat_response",
    "wait_for_terminal_status",
]
