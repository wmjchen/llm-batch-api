"""Shared pytest fixtures.

Postgres must be running (``docker compose -f docker-compose.test.yml up -d
postgres``) and ``TEST_DATABASE_URL`` exported. Tests run against a clean
schema: the suite applies ``alembic upgrade head`` once to the test database,
then truncates tables between tests so state-machine / dispatch tests later on
can rely on a deterministic starting point.

``engine``/``async_session_maker`` are swapped onto ``batch_llm_api.db`` so that
route code and dispatch code under test share the same engine instance.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql+psycopg://batch:batch@localhost:5432/batch_test",
)


@pytest.fixture(scope="session")
def event_loop():  # type: ignore[no-untyped-def]
    """One event loop for the whole test session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


def _apply_schema() -> None:
    """Run Alembic upgrade/downgrade from a fresh thread (no running loop).

    ``migrations/env.py`` calls ``asyncio.run`` for online mode, which cannot run
    from inside the test session's loop — a worker thread owns its own loop.
    """
    from alembic import command
    from alembic.config import Config

    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", TEST_DATABASE_URL)
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")


@pytest_asyncio.fixture(scope="session")
async def _schema() -> None:
    """Apply the real Alembic migration once, between sessions leave it in place."""
    await asyncio.to_thread(_apply_schema)


@pytest_asyncio.fixture
async def engine(_schema: None) -> AsyncIterator:  # type: ignore[no-untyped-def]
    eng = create_async_engine(TEST_DATABASE_URL, pool_pre_ping=True, future=True)
    try:
        yield eng
    finally:
        await eng.dispose()


@pytest_asyncio.fixture
async def session(
    engine,  # type: ignore[no-untyped-def]
) -> AsyncIterator[AsyncSession]:
    maker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    async with maker() as s:
        # Truncate every table except alembic_version so each test starts clean.
        await s.execute(
            text("TRUNCATE batch_lines, batches, files, idempotency RESTART IDENTITY CASCADE")
        )
        await s.commit()
        yield s
