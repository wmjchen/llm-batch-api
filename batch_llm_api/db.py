"""Async SQLAlchemy engine and request-scoped session dependency.

A single ``AsyncEngine`` is created per process from ``settings.database_url``
(spec §8: one combined uvicorn process; the dispatcher shares this engine). The
``get_db_session`` FastAPI dependency yields a fresh ``AsyncSession`` per request;
callers must use it as a context manager so the session is always closed.

Tests override ``engine``/``async_session_maker`` (see ``tests/conftest.py``) to
point at the throwaway ``TEST_DATABASE_URL`` schema.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from batch_llm_api.config import settings

engine: AsyncEngine = create_async_engine(
    settings.database_url,
    pool_pre_ping=True,
    future=True,
)

async_session_maker: async_sessionmaker[AsyncSession] = async_sessionmaker(
    engine,
    expire_on_commit=False,
    class_=AsyncSession,
)


async def get_db_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding a per-request ``AsyncSession``.

    The session is closed (but not committed) when the request ends; route code
    owns commit boundaries explicitly via ``session.commit()``.
    """
    async with async_session_maker() as session:
        yield session
