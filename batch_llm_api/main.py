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
from fastapi import FastAPI

from batch_llm_api.api.health import router as health_router
from batch_llm_api.config import settings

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
    log.info("service.starting", worker_concurrency=settings.worker_concurrency)
    yield
    log.info("service.stopping")


app = FastAPI(title="batch-llm-api", version="0.1.0", lifespan=lifespan)
app.include_router(health_router)
