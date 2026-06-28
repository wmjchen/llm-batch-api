"""T9 — guarded atomic transitions and the SKIP LOCKED line claim (spec §3).

Real Postgres is mandatory: the optimistic status guard, JSONB, and the
``FOR UPDATE SKIP LOCKED`` claim cannot be approximated on SQLite (spec §6).
The shared ``session`` fixture truncates every table between tests.

Two cases are emphasized per spec §6:
  - **concurrency** for the claim: ``asyncio.gather`` of multiple claimers on
    one batch must yield exactly one claimer per line and none double-claimed,
  - **illegal transitions** must no-op (0 rows) and return ``False`` rather
    than throw or silently succeed.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from batch_llm_api.dispatch import state
from batch_llm_api.models import Batch, BatchLine

pytestmark = pytest.mark.asyncio


# --- helpers -----------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(tz=UTC)


async def _refetch_batch(session, batch_id: str) -> Batch:  # type: ignore[no-untyped-def]
    """Re-read a Batch with ``populate_existing`` so the identity map cache (kept
    stale by ``expire_on_commit=False``) is replaced with fresh DB values after
    a committed UPDATE."""
    return (
        await session.execute(
            select(Batch).where(Batch.id == batch_id).execution_options(populate_existing=True)
        )
    ).scalar_one()


async def _refetch_line(session, line_id: str) -> BatchLine:  # type: ignore[no-untyped-def]
    return (
        await session.execute(
            select(BatchLine)
            .where(BatchLine.id == line_id)
            .execution_options(populate_existing=True)
        )
    ).scalar_one()


async def _make_batch(
    session,  # type: ignore[no-untyped-def]
    *,
    status: str = "validating",
    line_count: int = 0,
) -> Batch:
    batch = Batch(endpoint="/v1/chat/completions", input_file_id="file_x", status=status)
    session.add(batch)
    await session.flush()
    for i in range(line_count):
        session.add(
            BatchLine(
                batch_id=batch.id,
                line_no=i,
                custom_id=f"req-{i}",
                method="POST",
                url="/v1/chat/completions",
                body={"model": "openai/gpt-4o-mini"},
                provider="openai",
                upstream_model="gpt-4o-mini",
            )
        )
    await session.commit()
    return batch


async def _fresh_line_id(session, batch_id: str) -> str:  # type: ignore[no-untyped-def]
    line = (
        (await session.execute(select(BatchLine).where(BatchLine.batch_id == batch_id)))
        .scalars()
        .first()
    )
    assert line is not None
    return line.id


# --- legal batch transitions -------------------------------------------------


async def test_validating_to_in_progress(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session)
    when = _now()
    assert await state.batch_to_in_progress(session, batch.id, now=when)
    fetched = await _refetch_batch(session, batch.id)
    assert fetched is not None
    assert fetched.status == "in_progress"
    assert fetched.in_progress_at == when


async def test_validating_to_failed_validation(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session)
    when = _now()
    assert await state.batch_to_failed_validation(session, batch.id, now=when)
    fetched = await _refetch_batch(session, batch.id)
    assert fetched is not None
    assert fetched.status == "failed"
    assert fetched.failed_at == when


async def test_in_progress_to_finalizing(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress")
    when = _now()
    assert await state.batch_to_finalizing(session, batch.id, now=when)
    fetched = await _refetch_batch(session, batch.id)
    assert fetched is not None
    assert fetched.status == "finalizing"
    assert fetched.finalizing_at == when


async def test_finalizing_to_completed(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="finalizing")
    when = _now()
    assert await state.batch_to_completed(session, batch.id, now=when)
    fetched = await _refetch_batch(session, batch.id)
    assert fetched is not None
    assert fetched.status == "completed"
    assert fetched.completed_at == when


async def test_in_progress_to_cancelling_then_cancelled(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress")
    when = _now()
    assert await state.batch_to_cancelling(session, batch.id, now=when)
    assert await state.batch_to_cancelled(session, batch.id, now=when)
    fetched = await _refetch_batch(session, batch.id)
    assert fetched is not None
    assert fetched.status == "cancelled"
    assert fetched.cancelling_at == when
    assert fetched.cancelled_at == when


async def test_in_progress_to_failed_service_restart(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress")
    when = _now()
    assert await state.batch_to_failed_service_restart(session, batch.id, now=when)
    fetched = await _refetch_batch(session, batch.id)
    assert fetched is not None
    assert fetched.status == "failed"
    assert fetched.failed_at == when


async def test_in_progress_to_expired(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress")
    when = _now()
    assert await state.batch_to_expired(session, batch.id, now=when)
    fetched = await _refetch_batch(session, batch.id)
    assert fetched is not None
    assert fetched.status == "expired"
    assert fetched.expired_at == when


# --- illegal batch transitions (must no-op, return False) --------------------


async def test_skip_intermediate_status_returns_false(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session)  # validating
    # Cannot jump validating → completed directly.
    assert not await state.batch_to_completed(session, batch.id)
    fetched = await _refetch_batch(session, batch.id)
    assert fetched is not None
    assert fetched.status == "validating"
    assert fetched.completed_at is None


async def test_terminal_to_terminal_returns_false(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="completed")
    # Re-transitioning the same terminal status is illegal: source isn't finalizing.
    assert not await state.batch_to_completed(session, batch.id)
    fetched = await _refetch_batch(session, batch.id)
    assert fetched is not None
    assert fetched.status == "completed"


async def test_failed_back_to_in_progress_returns_false(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="failed")
    assert not await state.batch_to_finalizing(session, batch.id)
    fetched = await _refetch_batch(session, batch.id)
    assert fetched is not None
    assert fetched.status == "failed"


async def test_cancelled_back_to_in_progress_returns_false(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="cancelled")
    assert not await state.batch_to_finalizing(session, batch.id)
    fetched = await _refetch_batch(session, batch.id)
    assert fetched is not None
    assert fetched.status == "cancelled"


async def test_transition_missing_row_returns_false(session) -> None:  # type: ignore[no-untyped-def]
    assert not await state.batch_to_in_progress(session, "batch_does_not_exist")


# --- paused / resume bookkeeping --------------------------------------------


async def test_mark_paused_does_not_change_status(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress")
    until = _now() + timedelta(seconds=60)
    assert await state.mark_paused(session, batch.id, until=until)
    fetched = await _refetch_batch(session, batch.id)
    assert fetched is not None
    # Caller-visible status stays in_progress on pause (spec §3).
    assert fetched.status == "in_progress"
    assert fetched.paused_until == until


async def test_clear_paused(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress")
    await state.mark_paused(session, batch.id, until=_now() + timedelta(seconds=60))
    assert await state.clear_paused(session, batch.id)
    fetched = await _refetch_batch(session, batch.id)
    assert fetched is not None
    assert fetched.paused_until is None


async def test_mark_paused_missing_row_returns_false(session) -> None:  # type: ignore[no-untyped-def]
    assert not await state.mark_paused(
        session, "batch_missing", until=_now() + timedelta(seconds=60)
    )


# --- line claim: happy path + concurrency ------------------------------------


async def test_claim_returns_none_when_exhausted(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress", line_count=2)
    a = await state.claim_pending_line(session, batch.id)
    b = await state.claim_pending_line(session, batch.id)
    c = await state.claim_pending_line(session, batch.id)
    assert a is not None and b is not None
    assert {a.line_no, b.line_no} == {0, 1}
    assert c is None


async def test_claim_orders_by_line_no(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress", line_count=3)
    first = await state.claim_pending_line(session, batch.id)
    assert first is not None
    assert first.status == "in_progress"
    assert first.line_no == 0


async def test_claim_is_exclusive_under_concurrency(session, engine) -> None:  # type: ignore[no-untyped-def]
    """N concurrent claimers each pull one of the M pending lines.

    Each claimer opens its own ``AsyncSession`` from the shared engine (the
    production dispatcher spawns ``WORKER_CONCURRENCY`` tasks that share the
    engine but have independent sessions). ``FOR UPDATE SKIP LOCKED`` must
    ensure no two claimers take the same line, ever — concurrent duplicates
    would either re-send upstream or corrupt counters.

    Uses 8 sessions over 8 lines: the test passes iff exactly the 8 distinct
    line ids are returned and each session owns exactly one in_progress row.
    """
    from sqlalchemy.ext.asyncio import async_sessionmaker

    batch = await _make_batch(session, status="in_progress", line_count=8)
    maker = async_sessionmaker(engine, expire_on_commit=False)

    async def claim_one() -> BatchLine | None:
        async with maker() as s:
            return await state.claim_pending_line(s, batch.id)

    lines = await asyncio.gather(*[claim_one() for _ in range(8)])
    assert all(line is not None for line in lines), lines
    line_ids = [line.id for line in lines if line is not None]
    assert len(line_ids) == len(set(line_ids)), "a line was double-claimed"
    assert len(line_ids) == 8

    # The 9th claimer now finds nothing.
    lines_2 = await asyncio.gather(*[claim_one() for _ in range(2)])
    assert all(line is None for line in lines_2)


async def test_claim_isolates_batches(session) -> None:  # type: ignore[no-untyped-def]
    a = await _make_batch(session, status="in_progress", line_count=1)
    b = await _make_batch(session, status="in_progress", line_count=1)
    line = await state.claim_pending_line(session, a.id)
    assert line is not None
    assert line.batch_id == a.id
    # Batch A's claim must not consume a line from Batch B.
    remaining_a = (
        (
            await session.execute(
                select(BatchLine).where(BatchLine.batch_id == a.id, BatchLine.status == "pending")
            )
        )
        .scalars()
        .all()
    )
    remaining_b = (
        (
            await session.execute(
                select(BatchLine).where(BatchLine.batch_id == b.id, BatchLine.status == "pending")
            )
        )
        .scalars()
        .all()
    )
    assert remaining_a == []
    assert len(remaining_b) == 1


# --- line terminal transitions ---------------------------------------------


async def test_line_in_progress_to_completed_records_response(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress", line_count=1)
    line_id = await _fresh_line_id(session, batch.id)
    # Claim gets the line in_progress first.
    claimed = await state.claim_pending_line(session, batch.id)
    assert claimed is not None
    assert claimed.id == line_id
    assert await state.line_to_completed(session, line_id, response={"id": "chatcmpl-x"})
    fetched = await _refetch_line(session, line_id)
    assert fetched is not None
    assert fetched.status == "completed"
    assert fetched.response == {"id": "chatcmpl-x"}


async def test_line_in_progress_to_failed_records_error(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress", line_count=1)
    line_id = await _fresh_line_id(session, batch.id)
    claimed = await state.claim_pending_line(session, batch.id)
    assert claimed is not None
    assert await state.line_to_failed(
        session, line_id, error={"code": "invalid_request_error", "message": "bad"}
    )
    fetched = await _refetch_line(session, line_id)
    assert fetched is not None
    assert fetched.status == "failed"
    assert fetched.error == {"code": "invalid_request_error", "message": "bad"}


async def test_line_in_progress_to_cancelled(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress", line_count=1)
    line_id = await _fresh_line_id(session, batch.id)
    claimed = await state.claim_pending_line(session, batch.id)
    assert claimed is not None
    assert await state.line_to_cancelled(session, line_id)
    fetched = await _refetch_line(session, line_id)
    assert fetched is not None
    assert fetched.status == "cancelled"


async def test_line_pending_to_completed_is_illegal(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress", line_count=1)
    line_id = await _fresh_line_id(session, batch.id)
    # Skip the claim: line is still pending.
    assert not await state.line_to_completed(session, line_id, response={"id": "x"})
    fetched = await _refetch_line(session, line_id)
    assert fetched is not None
    assert fetched.status == "pending"
    assert fetched.response is None


async def test_line_completed_to_completed_is_illegal(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress", line_count=1)
    line_id = await _fresh_line_id(session, batch.id)
    await state.claim_pending_line(session, batch.id)
    assert await state.line_to_completed(session, line_id, response={"id": "x"})
    # Second completed → completed is illegal (source status must be in_progress).
    assert not await state.line_to_completed(session, line_id, response={"id": "y"})


# --- cancel_remaining_pending ------------------------------------------------


async def test_cancel_remaining_pending_only_flips_pending(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress", line_count=4)
    # Claim two lines (become in_progress), then mark one completed.
    first = await state.claim_pending_line(session, batch.id)
    second = await state.claim_pending_line(session, batch.id)
    assert first is not None and second is not None
    assert await state.line_to_completed(session, first.id, response={"id": "r"})

    # Two lines remain pending; two are non-pending (1 in_progress, 1 completed).
    count = await state.cancel_remaining_pending(session, batch.id)
    assert count == 2

    statuses = (
        (
            await session.execute(
                select(BatchLine).where(BatchLine.batch_id == batch.id).order_by(BatchLine.line_no)
            )
        )
        .scalars()
        .all()
    )
    by_line = {ln.line_no: ln.status for ln in statuses}
    assert by_line[0] == "completed"
    assert by_line[1] == "in_progress"  # untouched — claimed mid-flight
    assert by_line[2] == "cancelled"
    assert by_line[3] == "cancelled"


async def test_cancel_remaining_pending_zero_when_no_pending(session) -> None:  # type: ignore[no-untyped-def]
    batch = await _make_batch(session, status="in_progress", line_count=0)
    assert await state.cancel_remaining_pending(session, batch.id) == 0
