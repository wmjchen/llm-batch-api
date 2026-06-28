"""T11 — Batches retrieve / list endpoints (``GET /v1/batches``) — plan T11.

Exercises the read-only batch endpoints against real Postgres. The ``app``
fixture mounts only the batches router — retrieve/list don't need storage or a
provider registry, so the fixture set is minimal compared to T10's create
tests. Batch rows are planted directly via the ORM with explicit ``created_at``
values so cursor pagination is deterministic (no wall-clock races).

Coverage per the plan AC:
  - retrieve returns the OpenAI Batch shape; missing id → 404;
  - the official ``openai`` SDK round-trips the retrieve response (US-1);
  - list returns the cursor-page envelope (object/data/first_id/last_id/has_more);
  - list defaults to descending creation order (newest first);
  - ``after`` cursor paginates correctly with ``has_more`` boundaries;
  - limit defaults to 20, max 100 (422 outside);
  - all routes require bearer auth.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from batch_llm_api.api.batches import router as batches_router
from batch_llm_api.auth import get_authorized_keys
from batch_llm_api.db import get_db_session
from batch_llm_api.errors import BatchAPIError
from batch_llm_api.models import Batch

VALID_KEYS: frozenset[str] = frozenset({"dev-key"})
AUTH = {"Authorization": "Bearer dev-key"}

_BASE_TS = datetime(2026, 1, 1, tzinfo=UTC)


def _ts(minute: int) -> datetime:
    """Deterministic timestamp for ``created_at`` ordering tests."""
    return _BASE_TS + timedelta(minutes=minute)


def _make_app() -> FastAPI:
    app = FastAPI()
    app.include_router(batches_router)

    @app.exception_handler(BatchAPIError)
    async def _handle(_request, exc: BatchAPIError):  # type: ignore[no-untyped-def]
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=exc.status_code, content=exc.to_response())

    return app


# --- fixtures ----------------------------------------------------------------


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
async def db_session(maker, _truncate: None) -> AsyncIterator[AsyncSession]:  # type: ignore[no-untyped-def]
    async with maker() as s:
        yield s


@pytest_asyncio.fixture
async def app(maker, _truncate: None) -> AsyncIterator[FastAPI]:  # type: ignore[no-untyped-def]
    app = _make_app()

    async def _db() -> AsyncIterator[AsyncSession]:
        async with maker() as s:
            yield s

    app.dependency_overrides[get_db_session] = _db
    app.dependency_overrides[get_authorized_keys] = lambda: VALID_KEYS
    yield app
    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# --- helpers ----------------------------------------------------------------


async def _plant_batch(
    db: AsyncSession,
    *,
    status: str = "validating",
    created_at: datetime | None = None,
) -> Batch:
    ts = created_at or _ts(0)
    b = Batch(
        endpoint="/v1/chat/completions",
        input_file_id="file_planted",
        completion_window="24h",
        status=status,
        created_at=ts,
        expires_at=ts + timedelta(hours=24),
    )
    db.add(b)
    await db.flush()
    await db.commit()
    return b


# --- retrieve ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_retrieve_returns_batch_shape(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    b = await _plant_batch(db_session)
    resp = await client.get(f"/v1/batches/{b.id}", headers=AUTH)
    assert resp.status_code == 200, resp.text
    obj = resp.json()

    assert obj["object"] == "batch"
    assert obj["id"] == b.id
    assert obj["endpoint"] == "/v1/chat/completions"
    assert obj["completion_window"] == "24h"
    assert obj["status"] == "validating"
    assert obj["input_file_id"] == "file_planted"
    assert obj["output_file_id"] is None
    assert obj["error_file_id"] is None
    assert obj["errors"] is None
    assert obj["request_counts"] == {"total": 0, "completed": 0, "failed": 0}
    assert obj["created_at"] is not None
    assert obj["expires_at"] is not None


@pytest.mark.asyncio
async def test_retrieve_round_trips_with_openai_sdk(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """Drop-in SDK must parse the retrieve response without coercion (US-1)."""
    from openai.types.batch import Batch as SdkBatch

    b = await _plant_batch(db_session, status="in_progress")
    resp = await client.get(f"/v1/batches/{b.id}", headers=AUTH)
    assert resp.status_code == 200, resp.text
    parsed = SdkBatch.model_validate(resp.json())
    assert parsed.id == b.id
    assert parsed.status == "in_progress"


@pytest.mark.asyncio
async def test_retrieve_missing_returns_404(client: httpx.AsyncClient) -> None:
    resp = await client.get("/v1/batches/batch_nope", headers=AUTH)
    assert resp.status_code == 404
    err = resp.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert err["code"] == "not_found"


# --- list --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_empty_returns_envelope(client: httpx.AsyncClient) -> None:
    resp = await client.get("/v1/batches", headers=AUTH)
    assert resp.status_code == 200
    obj = resp.json()
    assert obj["object"] == "list"
    assert obj["data"] == []
    assert obj["has_more"] is False
    assert obj["first_id"] is None
    assert obj["last_id"] is None


@pytest.mark.asyncio
async def test_list_returns_batches_in_desc_order(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    ids: list[str] = []
    for i in range(3):
        b = await _plant_batch(db_session, created_at=_ts(i))
        ids.append(b.id)

    resp = await client.get("/v1/batches", headers=AUTH)
    assert resp.status_code == 200
    obj = resp.json()
    # desc: newest first → [ids[2], ids[1], ids[0]]
    assert [b["id"] for b in obj["data"]] == list(reversed(ids))
    assert obj["first_id"] == ids[2]
    assert obj["last_id"] == ids[0]
    assert obj["has_more"] is False


@pytest.mark.asyncio
async def test_list_after_cursor_paginates(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    ids: list[str] = []
    for i in range(5):
        b = await _plant_batch(db_session, created_at=_ts(i))
        ids.append(b.id)

    # desc order: [ids[4], ids[3], ids[2], ids[1], ids[0]]
    # limit=2 → first page = [ids[4], ids[3]] with has_more
    page = await client.get("/v1/batches?limit=2", headers=AUTH)
    obj = page.json()
    assert [b["id"] for b in obj["data"]] == [ids[4], ids[3]]
    assert obj["has_more"] is True
    assert obj["last_id"] == ids[3]

    # after=ids[3] → [ids[2], ids[1]] with has_more
    page2 = await client.get(f"/v1/batches?limit=2&after={ids[3]}", headers=AUTH)
    obj2 = page2.json()
    assert [b["id"] for b in obj2["data"]] == [ids[2], ids[1]]
    assert obj2["has_more"] is True

    # after=ids[1] → [ids[0]] final page
    page3 = await client.get(f"/v1/batches?limit=2&after={ids[1]}", headers=AUTH)
    obj3 = page3.json()
    assert [b["id"] for b in obj3["data"]] == [ids[0]]
    assert obj3["has_more"] is False


@pytest.mark.asyncio
async def test_list_default_limit_is_20(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    for i in range(25):
        await _plant_batch(db_session, created_at=_ts(i))

    resp = await client.get("/v1/batches", headers=AUTH)
    obj = resp.json()
    assert len(obj["data"]) == 20
    assert obj["has_more"] is True


@pytest.mark.asyncio
async def test_list_limit_over_100_returns_422(client: httpx.AsyncClient) -> None:
    resp = await client.get("/v1/batches?limit=101", headers=AUTH)
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_list_limit_zero_returns_422(client: httpx.AsyncClient) -> None:
    resp = await client.get("/v1/batches?limit=0", headers=AUTH)
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_list_sdk_round_trips(client: httpx.AsyncClient, db_session: AsyncSession) -> None:
    """Each list item parses as an ``openai.types.batch.Batch`` (US-1)."""
    from openai.types.batch import Batch as SdkBatch

    for i in range(2):
        await _plant_batch(db_session, created_at=_ts(i))

    resp = await client.get("/v1/batches", headers=AUTH)
    assert resp.status_code == 200
    obj = resp.json()
    assert obj["object"] == "list"
    for item in obj["data"]:
        SdkBatch.model_validate(item)


# --- auth guard --------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_routes_require_bearer(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    b = await _plant_batch(db_session)
    for method, path in [
        ("GET", "/v1/batches"),
        ("GET", f"/v1/batches/{b.id}"),
    ]:
        resp = await client.request(method, path)
        assert resp.status_code == 401, (method, path)
        assert resp.json()["error"]["code"] in (
            "missing_authorization",
            "invalid_api_key",
        )
