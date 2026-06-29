"""FastAPI application entrypoint for the batch-llm-api service.

Mounts route groups in the order required by spec §4 (route ordering):
``/healthz`` first. ``/v1/batches`` and ``/v1/files`` must be mounted before
the ``/v1/*`` catch-all proxy; ``/admin`` is reserved for a future read-only
view. Those mounts arrive in later tasks.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

import httpx
import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from batch_llm_api.api.batches import router as batches_router
from batch_llm_api.api.files import router as files_router
from batch_llm_api.api.health import router as health_router
from batch_llm_api.api.proxy import router as proxy_router
from batch_llm_api.api.proxy import set_proxy_client
from batch_llm_api.config import settings
from batch_llm_api.dispatch.scheduler import Scheduler
from batch_llm_api.dispatch.worker import Worker
from batch_llm_api.errors import BatchAPIError
from batch_llm_api.limiters import LimiterRegistry, SystemClock, set_limiters
from batch_llm_api.providers import ProviderConfigError, load_providers, set_registry
from batch_llm_api.storage import get_storage

log = structlog.get_logger(__name__)


def configure_logging() -> None:
    """Wire structlog as the structured logging backend."""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        cache_logger_on_first_use=True,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    # Load upstream profiles once at boot (spec §8: no hot-reload). A missing
    # file or unset key env var is fatal — the dispatcher cannot run without
    # credentials, and failing loud on misconfig beats silent first-request 500s.
    try:
        registry = load_providers(settings.providers_file)
    except ProviderConfigError as exc:
        log.error("providers.load_failed", error=str(exc))
        raise
    set_registry(registry)

    # Per-key RPS/TPM limiters must be initialized before the worker starts
    # (get_limiters() raises RuntimeError if not set).  Single shared clock so
    # RPS pacing, TPM windows, and paused_until share one time source.
    clock = SystemClock()
    set_limiters(LimiterRegistry(clock))

    # Bootstrap the storage directories once on startup so the first request
    # never pays the mkdir cost and a missing root is caught at boot, not mid-upload.
    await get_storage().ensure_dirs()
    log.info("service.starting", worker_concurrency=settings.worker_concurrency)

    # Spawn the dispatcher worker (spec §8: one process, WORKER_CONCURRENCY
    # concurrent batch-tasks) and the scheduler (expiry sweep + startup scan;
    # T14). The startup scan runs BEFORE the worker starts so non-terminal
    # batches left by a previous crash are recovered (failed / re-finalized /
    # cancelled) before the dispatcher would silently pick them up.
    storage = get_storage()
    scheduler = Scheduler(clock=clock, storage=storage)
    await scheduler.startup_scan()

    worker = Worker(
        client=httpx.AsyncClient(timeout=httpx.Timeout(120.0)),
        clock=clock,
        storage=storage,
    )
    worker_task = asyncio.create_task(worker.run(), name="dispatch-worker")
    sweep_task = asyncio.create_task(scheduler.run(), name="scheduler-sweep")

    # Proxy upstream client — separate from the dispatcher's so the unthrottled
    # proxy path never contends with batch dispatch for connection slots.
    proxy_client = httpx.AsyncClient(timeout=httpx.Timeout(120.0))
    set_proxy_client(proxy_client)

    try:
        yield
    finally:
        await worker.stop()
        await scheduler.stop()
        await proxy_client.aclose()
        worker_task.cancel()
        sweep_task.cancel()
        with suppress(asyncio.CancelledError):
            await worker_task
        with suppress(asyncio.CancelledError):
            await sweep_task
    log.info("service.stopping")


app = FastAPI(title="batch-llm-api", version="0.1.0", lifespan=lifespan)
app.include_router(health_router)
# Mount /v1/batches and /v1/files before the /v1/* catch-all proxy (T15) so
# they aren't shadowed (spec §4 route ordering). Order matters because the
# catch-all is a prefix match; both batch and file routers declare distinct
# prefixes that would otherwise be swallowed by /v1/*.
app.include_router(batches_router)
app.include_router(files_router)
# Mount the /v1/* catch-all proxy LAST so /v1/batches and /v1/files (mounted
# above) are never shadowed by the prefix match (spec §4 route ordering).
app.include_router(proxy_router)


@app.exception_handler(BatchAPIError)
async def batch_api_error_handler(_request: Request, exc: BatchAPIError) -> JSONResponse:
    """Render any domain error as the OpenAI-shaped error envelope (T3)."""
    return JSONResponse(status_code=exc.status_code, content=exc.to_response())
