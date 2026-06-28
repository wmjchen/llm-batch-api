"""T11 — Batches cancel endpoint (``POST /v1/batches/{id}/cancel``) — plan T11.

Exercises cancel against real Postgres. Batch rows are planted directly via the
ORM (bypassing the create endpoint) so non-``validating`` statuses are reachable
without the dispatcher. Post-cancel DB state is queried through a **fresh
session** (``maker``) so the identity-map cache of the plant session doesn't
mask committed transitions.

Coverage per the plan AC:
  - cancel moves ``in_progress → cancelled`` synchronously with
    ``cancelling_at`` / ``cancelled_at`` set;
  - remaining ``pending`` lines flip to ``cancelled``;
  - cancel-during-paused clears ``paused_until`` (spec §6);
  - the official ``openai`` SDK round-trips the cancelled Batch (US-1);
  - non-``in_progress`` statuses → 409 ``Cannot cancel a batch with status
    '<status>'.`` (parametrized over each non-cancelable state);
  - missing batch → 404;
  - cancel requires bearer auth.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from batch_llm_api.api.batches import router as batches_router
from batch_llm_api.auth import get_authorized_keys
from batch_llm_api.db import get_db_session
from batch_llm_api.errors import BatchAPIError
from batch_llm_api.models import Batch, BatchLine

VALID_KEYS: frozenset[str] = frozenset({"dev-key"})
AUTH = {"Authorization": "Bearer dev-key"}

_BASE_TS = datetime(2026, 1, 1, tzinfo=UTC)

# Every status that is NOT ``in_progress`` must be rejected by cancel (spec §3
# state machine + OpenAI parity: 409 "Cannot cancel a batch with status '<s>'.").
_NON_CANCELABLE_STATUSES: list[str] = [
    "validating",
    "finalizing",
    "completed",
    "failed",
    "expired",
    "cancelling",
    "cancelled",
]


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
    status: str = "in_progress",
    paused_until: datetime | None = None,
    n_lines: int = 0,
) -> Batch:
    """Insert a batch row directly plus ``n_lines`` pending BatchLine rows.

    Bypasses the create endpoint so tests can plant any status (``completed``,
    ``cancelling``, etc.) without the dispatcher. Line bodies carry a valid
    ``provider/model`` split so the data is realistic, but the cancel route
    never reads line bodies so the values are immaterial here.
    """
    ts = _BASE_TS
    b = Batch(
        endpoint="/v1/chat/completions",
        input_file_id="file_planted",
        completion_window="24h",
        status=status,
        created_at=ts,
        expires_at=ts + timedelta(hours=24),
        paused_until=paused_until,
    )
    db.add(b)
    await db.flush()
    for i in range(n_lines):
        db.add(
            BatchLine(
                batch_id=b.id,
                line_no=i,
                custom_id=f"req-{i}",
                method="POST",
                url="/v1/chat/completions",
                body={"model": "openai/gpt-4o-mini"},
                provider="openai",
                upstream_model="gpt-4o-mini",
            )
        )
    await db.commit()
    return b


# --- happy path --------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_in_progress_moves_to_cancelled(
    client: httpx.AsyncClient, maker: async_sessionmaker[AsyncSession]
) -> None:
    async with maker() as s:
        b = await _plant_batch(s, n_lines=3)

    resp = await client.post(f"/v1/batches/{b.id}/cancel", headers=AUTH)
    assert resp.status_code == 200, resp.text
    obj = resp.json()

    assert obj["id"] == b.id
    assert obj["status"] == "cancelled"
    assert obj["cancelling_at"] is not None
    assert obj["cancelled_at"] is not None
    assert obj["cancelling_at"] <= obj["cancelled_at"]


@pytest.mark.asyncio
async def test_cancel_round_trips_with_openai_sdk(
    client: httpx.AsyncClient, maker: async_sessionmaker[AsyncSession]
) -> None:
    from openai.types.batch import Batch as SdkBatch

    async with maker() as s:
        b = await _plant_batch(s, n_lines=1)

    resp = await client.post(f"/v1/batches/{b.id}/cancel", headers=AUTH)
    assert resp.status_code == 200, resp.text
    parsed = SdkBatch.model_validate(resp.json())
    assert parsed.id == b.id
    assert parsed.status == "cancelled"
    assert parsed.cancelled_at is not None


@pytest.mark.asyncio
async def test_cancel_marks_pending_lines_cancelled(
    client: httpx.AsyncClient, maker: async_sessionmaker[AsyncSession]
) -> None:
    async with maker() as s:
        b = await _plant_batch(s, n_lines=3)

    resp = await client.post(f"/v1/batches/{b.id}/cancel", headers=AUTH)
    assert resp.status_code == 200

    # Fresh session: the route's committed transitions are visible without
    # identity-map staleness.
    async with maker() as s:
        lines = (
            (
                await s.execute(
                    select(BatchLine).where(BatchLine.batch_id == b.id).order_by(BatchLine.line_no)
                )
            )
            .scalars()
            .all()
        )
        assert len(lines) == 3
        assert all(line.status == "cancelled" for line in lines)

        batch = await s.get(Batch, b.id)
        assert batch is not None
        assert batch.status == "cancelled"


@pytest.mark.asyncio
async def test_cancel_clears_paused_until(
    client: httpx.AsyncClient, maker: async_sessionmaker[AsyncSession]
) -> None:
    future = datetime.now(UTC) + timedelta(seconds=60)
    async with maker() as s:
        b = await _plant_batch(s, paused_until=future)
        assert b.paused_until is not None

    resp = await client.post(f"/v1/batches/{b.id}/cancel", headers=AUTH)
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "cancelled"

    async with maker() as s:
        batch = await s.get(Batch, b.id)
    assert batch is not None
    assert batch.paused_until is None


# --- non-cancelable states → 409 --------------------------------------------


@pytest.mark.parametrize("status", _NON_CANCELABLE_STATUSES)
@pytest.mark.asyncio
async def test_cancel_non_in_progress_returns_409(
    status: str,
    client: httpx.AsyncClient,
    maker: async_sessionmaker[AsyncSession],
) -> None:
    async with maker() as s:
        b = await _plant_batch(s, status=status)

    resp = await client.post(f"/v1/batches/{b.id}/cancel", headers=AUTH)
    assert resp.status_code == 409
    err = resp.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert status in err["message"]
    # The batch is unchanged.
    async with maker() as s:
        batch = await s.get(Batch, b.id)
    assert batch is not None
    assert batch.status == status


# --- missing → 404 -----------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_missing_returns_404(client: httpx.AsyncClient) -> None:
    resp = await client.post("/v1/batches/batch_nope/cancel", headers=AUTH)
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_found"


# --- auth guard --------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_requires_bearer(
    client: httpx.AsyncClient, maker: async_sessionmaker[AsyncSession]
) -> None:
    async with maker() as s:
        b = await _plant_batch(s, n_lines=1)

    resp = await client.post(f"/v1/batches/{b.id}/cancel")
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] in ("missing_authorization", "invalid_api_key")
