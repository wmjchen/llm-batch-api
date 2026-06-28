"""FastAPI application entrypoint for the batch-llm-api service.

Mounts route groups in the order required by spec §4 (route ordering):
``/healthz`` first. ``/v1/batches`` and ``/v1/files`` must be mounted before
the ``/v1/*`` catch-all proxy; ``/admin`` is reserved for a future read-only
view. Those mounts arrive in later tasks.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from batch_llm_api.api.batches import router as batches_router
from batch_llm_api.api.files import router as files_router
from batch_llm_api.api.health import router as health_router
from batch_llm_api.config import settings
from batch_llm_api.errors import BatchAPIError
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
    # Bootstrap the storage directories once on startup so the first request
    # never pays the mkdir cost and a missing root is caught at boot, not mid-upload.
    await get_storage().ensure_dirs()
    log.info("service.starting", worker_concurrency=settings.worker_concurrency)
    yield
    log.info("service.stopping")


app = FastAPI(title="batch-llm-api", version="0.1.0", lifespan=lifespan)
app.include_router(health_router)
# Mount /v1/batches and /v1/files before the /v1/* catch-all proxy (T15) so
# they aren't shadowed (spec §4 route ordering). Order matters because the
# catch-all is a prefix match; both batch and file routers declare distinct
# prefixes that would otherwise be swallowed by /v1/*.
app.include_router(batches_router)
app.include_router(files_router)


@app.exception_handler(BatchAPIError)
async def batch_api_error_handler(_request: Request, exc: BatchAPIError) -> JSONResponse:
    """Render any domain error as the OpenAI-shaped error envelope (T3)."""
    return JSONResponse(status_code=exc.status_code, content=exc.to_response())
