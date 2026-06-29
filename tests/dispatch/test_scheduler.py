"""T14 — Expiry sweep & startup scan (spec §3, §6; plan T14).

Real Postgres + injectable clock.  Exercises both scheduler surfaces:

  * **startup_scan** — recovers non-terminal batches left by a crash to a
    terminal state via each status's *legal* state-machine edge (never
    fabricates an illegal transition). ``in_progress``/``validating`` →
    ``failed`` with ``service_restart`` errors; ``finalizing`` → recovered
    via T13's idempotent ``finalize_batch``; ``cancelling`` → ``cancelled``.
  * **_sweep_once (expiry)** — transitions overdue ``in_progress`` batches →
    ``expired``.  Expiry takes precedence over pause: a paused batch whose
    24h window closed still expires.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from batch_llm_api.dispatch import state
from batch_llm_api.dispatch.scheduler import _SERVICE_RESTART_ERRORS, Scheduler
from batch_llm_api.models import Batch, BatchLine
from batch_llm_api.storage import Storage, StorageLimits

pytestmark = pytest.mark.asyncio

_FUTURE = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class FakeClock:
    """Deterministic clock: sleep advances logical time, no wall dependency."""

    def __init__(self, start: datetime | None = None) -> None:
        self._now = start if start is not None else _FUTURE

    def now(self) -> datetime:
        return self._now

    async def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self._now += timedelta(seconds=seconds)

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)


@pytest.fixture
def tmp_storage(tmp_path) -> Storage:  # type: ignore[no-untyped-def]
    return Storage(Path(tmp_path), StorageLimits(max_bytes=10 * 1024 * 1024, max_lines=10_000))


def _make_scheduler(  # type: ignore[no-untyped-def]
    engine,
    clock,
    tmp_storage,
    *,
    sweep_interval: float = 0.01,
) -> Scheduler:
    """Build a Scheduler pointed at the test engine + tmp storage.

    ``sweep_interval`` is tiny so ``run()`` iterates fast in tests; tests that
    exercise ``run()`` call ``stop()`` after one cycle rather than waiting.
    """
    return Scheduler(
        clock=clock,
        storage=tmp_storage,
        session_maker=async_sessionmaker(engine, expire_on_commit=False),
        sweep_interval=sweep_interval,
    )


async def _make_batch(  # type: ignore[no-untyped-def]
    session,
    *,
    status: str = "in_progress",
    expires_at: datetime | None = None,
    paused_until: datetime | None = None,
    line_count: int = 0,
) -> Batch:
    batch = Batch(
        endpoint="/v1/chat/completions",
        input_file_id="file_x",
        status=status,
        created_at=datetime.now(tz=UTC) - timedelta(hours=2),
        expires_at=expires_at,
        paused_until=paused_until,
    )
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
                body={
                    "model": "openai/gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                provider="openai",
                upstream_model="gpt-4o-mini",
            )
        )
    await session.commit()
    return batch


async def _refetch(session, row_id: str) -> Batch:  # type: ignore[no-untyped-def]
    return (
        await session.execute(
            select(Batch).where(Batch.id == row_id).execution_options(populate_existing=True)
        )
    ).scalar_one()


async def _claim_all(session, batch_id: str) -> list[BatchLine]:  # type: ignore[no-untyped-def]
    """Claim every pending line so transition guards admit completion."""
    claimed: list[BatchLine] = []
    while True:
        ln = await state.claim_pending_line(session, batch_id)
        if ln is None:
            break
        claimed.append(ln)
    return claimed


# ---------------------------------------------------------------------------
# Expiry sweep (_sweep_once)
# ---------------------------------------------------------------------------


async def test_sweep_expires_overdue_in_progress(session, engine) -> None:  # type: ignore[no-untyped-def]
    """An in_progress batch past its expires_at → expired."""
    clock = FakeClock(start=_FUTURE)
    scheduler = _make_scheduler(engine, clock, None)  # type: ignore[arg-type]

    # expires_at is in the past relative to clock.now().
    batch = await _make_batch(
        session, status="in_progress", expires_at=_FUTURE - timedelta(seconds=1)
    )

    expired = await scheduler._sweep_once()
    assert expired == 1

    fetched = await _refetch(session, batch.id)
    assert fetched.status == "expired"
    assert fetched.expired_at is not None


async def test_sweep_leaves_non_overdue_batch_alone(session, engine) -> None:  # type: ignore[no-untyped-def]
    """An in_progress batch not yet past expires_at is untouched."""
    clock = FakeClock(start=_FUTURE)
    scheduler = _make_scheduler(engine, clock, None)  # type: ignore[arg-type]

    batch = await _make_batch(
        session, status="in_progress", expires_at=_FUTURE + timedelta(hours=1)
    )

    expired = await scheduler._sweep_once()
    assert expired == 0
    fetched = await _refetch(session, batch.id)
    assert fetched.status == "in_progress"


async def test_sweep_expires_paused_batch_past_window(session, engine) -> None:  # type: ignore[no-untyped-def]
    """Expiry takes precedence over pause (spec §6).

    A paused batch (paused_until > now) whose 24h window closed still expires
    — callers see ``expired``, not an indefinitely-paused ``in_progress``.
    """
    clock = FakeClock(start=_FUTURE)
    scheduler = _make_scheduler(engine, clock, None)  # type: ignore[arg-type]

    batch = await _make_batch(
        session,
        status="in_progress",
        expires_at=_FUTURE - timedelta(seconds=1),
        paused_until=_FUTURE + timedelta(seconds=60),  # still paused...
    )

    expired = await scheduler._sweep_once()
    assert expired == 1
    fetched = await _refetch(session, batch.id)
    assert fetched.status == "expired"


async def test_sweep_skips_terminal_batches_with_past_expires_at(session, engine) -> None:  # type: ignore[no-untyped-def]
    """Terminal batches (completed/cancelled/failed/expired) are not swept.

    They're filtered out by ``WHERE status='in_progress'`` before the guard,
    so they don't even reach ``batch_to_expired`` (no illegal_transition log).
    """
    clock = FakeClock(start=_FUTURE)
    scheduler = _make_scheduler(engine, clock, None)  # type: ignore[arg-type]

    for terminal in ("completed", "cancelled", "failed", "expired"):
        await _make_batch(session, status=terminal, expires_at=_FUTURE - timedelta(seconds=1))

    expired = await scheduler._sweep_once()
    assert expired == 0


async def test_sweep_skips_null_expires_at(session, engine) -> None:  # type: ignore[no-untyped-def]
    """An in_progress batch with no expires_at is never expired (defensive)."""
    clock = FakeClock(start=_FUTURE)
    scheduler = _make_scheduler(engine, clock, None)  # type: ignore[arg-type]

    batch = await _make_batch(session, status="in_progress", expires_at=None)
    expired = await scheduler._sweep_once()
    assert expired == 0
    fetched = await _refetch(session, batch.id)
    assert fetched.status == "in_progress"


# ---------------------------------------------------------------------------
# Startup scan — per-state recovery
# ---------------------------------------------------------------------------


async def test_startup_scan_fails_in_progress_with_service_restart(session, engine) -> None:  # type: ignore[no-untyped-def]
    """in_progress → failed with errors.data[0].code='service_restart'."""
    clock = FakeClock(start=_FUTURE)
    scheduler = _make_scheduler(engine, clock, None)  # type: ignore[arg-type]

    batch = await _make_batch(session, status="in_progress")

    await scheduler.startup_scan()

    fetched = await _refetch(session, batch.id)
    assert fetched.status == "failed"
    assert fetched.failed_at is not None
    assert fetched.errors is not None
    assert fetched.errors["data"][0]["code"] == "service_restart"


async def test_startup_scan_fails_validating_with_service_restart(session, engine) -> None:  # type: ignore[no-untyped-def]
    """validating → failed with service_restart errors (legal edge)."""
    clock = FakeClock(start=_FUTURE)
    scheduler = _make_scheduler(engine, clock, None)  # type: ignore[arg-type]

    batch = await _make_batch(session, status="validating")

    await scheduler.startup_scan()

    fetched = await _refetch(session, batch.id)
    assert fetched.status == "failed"
    assert fetched.errors is not None
    assert fetched.errors["data"][0]["code"] == "service_restart"


async def test_startup_scan_recovers_finalizing_to_completed(session, engine, tmp_storage) -> None:  # type: ignore[no-untyped-def]
    """finalizing → completed via T13 re-finalize (idempotent recovery).

    The scheduler hands a mid-finish batch to ``finalize_batch``, which
    reassembles output/error JSONL from ``batch_lines`` and transitions to
    ``completed`` — no illegal ``finalizing → failed`` edge fabricated.
    """
    await tmp_storage.ensure_dirs()
    clock = FakeClock(start=_FUTURE)
    scheduler = _make_scheduler(engine, clock, tmp_storage)

    batch = await _make_batch(session, status="finalizing", line_count=2)
    # Resolve all lines so finalize can complete:
    lines = await _claim_all(session, batch.id)
    for ln in lines:
        await state.line_to_completed(
            session, ln.id, response={"status_code": 200, "body": {"id": f"chatcmpl-{ln.line_no}"}}
        )

    await scheduler.startup_scan()

    fetched = await _refetch(session, batch.id)
    assert fetched.status == "completed"
    assert fetched.output_file_id is not None
    assert fetched.request_counts_completed == 2


async def test_startup_scan_completes_cancelling_to_cancelled(session, engine) -> None:  # type: ignore[no-untyped-def]
    """cancelling → cancelled (the legal terminal edge for a cancel in flight)."""
    clock = FakeClock(start=_FUTURE)
    scheduler = _make_scheduler(engine, clock, None)  # type: ignore[arg-type]

    batch = await _make_batch(session, status="cancelling")

    await scheduler.startup_scan()

    fetched = await _refetch(session, batch.id)
    assert fetched.status == "cancelled"
    assert fetched.cancelled_at is not None


async def test_startup_scan_leaves_terminal_batches_untouched(session, engine) -> None:  # type: ignore[no-untyped-def]
    """Terminal batches (completed/failed/expired/cancelled) are not recovered."""
    clock = FakeClock(start=_FUTURE)
    scheduler = _make_scheduler(engine, clock, None)  # type: ignore[arg-type]

    planted: dict[str, str] = {}
    for terminal in ("completed", "failed", "expired", "cancelled"):
        b = await _make_batch(session, status=terminal)
        planted[terminal] = b.id

    await scheduler.startup_scan()

    for terminal, bid in planted.items():
        fetched = await _refetch(session, bid)
        assert fetched.status == terminal  # unchanged


async def test_startup_scan_clean_when_no_work(session, engine) -> None:  # type: ignore[no-untyped-def]
    """A DB with only terminal batches → scan is a no-op (no transitions)."""
    clock = FakeClock(start=_FUTURE)
    scheduler = _make_scheduler(engine, clock, None)  # type: ignore[arg-type]

    await _make_batch(session, status="completed")
    await _make_batch(session, status="cancelled")

    # Should not raise; just logs "clean".
    await scheduler.startup_scan()


# ---------------------------------------------------------------------------
# run() loop lifecycle
# ---------------------------------------------------------------------------


async def test_run_loop_stops_cleanly(session, engine) -> None:  # type: ignore[no-untyped-def]
    """stop() exits the sweep loop without hanging."""
    import asyncio

    clock = FakeClock(start=_FUTURE)
    scheduler = _make_scheduler(engine, clock, None)  # type: ignore[arg-type]

    task = asyncio.create_task(scheduler.run())
    # Let the loop tick once.
    await asyncio.sleep(0.02)
    await scheduler.stop()
    await asyncio.wait_for(task, timeout=2.0)


async def test_run_loop_expires_overdue_during_loop(session, engine) -> None:  # type: ignore[no-untyped-def]
    """The periodic loop picks up an overdue batch created after the prior cycle."""
    import asyncio

    clock = FakeClock(start=_FUTURE)
    scheduler = _make_scheduler(engine, clock, None)  # type: ignore[arg-type]

    batch = await _make_batch(
        session, status="in_progress", expires_at=_FUTURE - timedelta(seconds=1)
    )

    task = asyncio.create_task(scheduler.run())
    # Let one sweep iteration run.
    await asyncio.sleep(0.05)
    await scheduler.stop()
    await asyncio.wait_for(task, timeout=2.0)

    fetched = await _refetch(session, batch.id)
    assert fetched.status == "expired"


# ---------------------------------------------------------------------------
# Error on errors (error shape helper + idempotency on duplicate startup_scan)
# ---------------------------------------------------------------------------


async def test_service_restart_error_shape() -> None:  # type: ignore[no-untyped-def]
    """The service_restart error envelope matches the OpenAI errors.data shape."""
    assert _SERVICE_RESTART_ERRORS["object"] == "list"
    data = _SERVICE_RESTART_ERRORS["data"]
    assert isinstance(data, list)
    assert data[0]["code"] == "service_restart"
    assert "message" in data[0]
    assert isinstance(data[0]["message"], str)


async def test_startup_scan_idempotent_on_re_run(session, engine) -> None:  # type: ignore[no-untyped-def]
    """Running startup_scan twice is a no-op the second time.

    After the first scan, all non-terminal batches are terminal; the second
    scan finds nothing to recover and returns cleanly.
    """
    clock = FakeClock(start=_FUTURE)
    scheduler = _make_scheduler(engine, clock, None)  # type: ignore[arg-type]

    batch = await _make_batch(session, status="in_progress")

    await scheduler.startup_scan()
    first = await _refetch(session, batch.id)
    assert first.status == "failed"

    # Second scan: nothing non-terminal remains.
    await scheduler.startup_scan()
    second = await _refetch(session, batch.id)
    assert second.status == "failed"
    # State is byte-stable: no double-transition, no shift in errors.
    assert second.errors == first.errors
