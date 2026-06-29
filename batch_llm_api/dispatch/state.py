"""Guarded atomic status transitions for ``batches`` and ``batch_lines`` (spec §3).

Every transition is implemented as ``UPDATE … WHERE id=$1 AND status=$expected``
using SQLAlchemy 2 async constructs (no f-string / ``%`` SQL — spec §7). The
guard makes each transition **atomic and optimistic**: if the current status
isn't the expected source, zero rows update and the helper returns ``False`` —
the caller treats that as "someone else moved the state" and must no-op, never
force the transition. Confirmed moves return ``True``.

Per spec §3 the legal edges are::

    validating ──► in_progress ──► finalizing ──► completed
                  │  ▲   (pause: paused_until set, status stays in_progress)
                  ▼
            (TPM/pause → release worker → resume after 60s)
    validating ──► failed           (validation error)
    in_progress ──► cancelling ──► cancelled
    in_progress ──► failed           (service_restart only, startup scan)
    in_progress ──► expired          (sweep on expires_at)

    batch_lines: pending ──► in_progress ──► completed|failed|cancelled

The line claim uses ``SELECT … FOR UPDATE SKIP LOCKED`` so concurrent workers
each pick distinct lines without blocking one another (the durable queue,
spec §6).

Time-sensitive fields (``in_progress_at``, ``finalizing_at``, …, ``paused_until``)
are written from an injectable ``now`` clock so tests don't depend on wall time
(spec §6 testing requirements).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, cast

import structlog
from sqlalchemy import func, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession

from batch_llm_api.models import Batch, BatchLine

log = structlog.get_logger(__name__)


def _now(now: datetime | None) -> datetime:
    return now if now is not None else datetime.now(tz=UTC)


async def transition(
    session: AsyncSession,
    model: type[Batch] | type[BatchLine],
    row_id: str,
    *,
    from_status: str,
    to_status: str,
    now: datetime | None = None,
    **extra_values: Any,
) -> bool:
    """Guarded atomic status flip with optional extra column writes.

    Issues ``UPDATE <table> SET status=:to, ... WHERE id=:id AND status=:from``
    and commits the transaction so the guard is durable for concurrent callers
    (otherwise the surrounding session's later commit could still roll back the
    transition; committing here matches the optimistic-locking contract —
    `FOR UPDATE SKIP LOCKED`-style claimers must observe the change promptly).

    Returns whether exactly one row was updated. Zero rows means the source
    status was no longer ``from_status``: someone else moved the state first,
    which the caller must observe (log + no-op) per spec §3.
    """
    values: dict[str, Any] = {"status": to_status}
    values.update(extra_values)
    stmt = update(model).where(model.id == row_id, model.status == from_status).values(**values)
    result = cast(CursorResult[Any], await session.execute(stmt))
    await session.commit()
    updated = result.rowcount == 1
    if not updated:
        log.info(
            "state.illegal_transition",
            table=model.__tablename__,
            row_id=row_id,
            from_status=from_status,
            to_status=to_status,
        )
    return updated


# --- batch transitions -------------------------------------------------------


async def batch_to_in_progress(
    session: AsyncSession,
    batch_id: str,
    *,
    now: datetime | None = None,
) -> bool:
    """``validating → in_progress`` — dispatcher pickup of a freshly created batch."""
    return await transition(
        session,
        Batch,
        batch_id,
        from_status="validating",
        to_status="in_progress",
        now=now,
        in_progress_at=_now(now),
    )


async def batch_to_failed_validation(
    session: AsyncSession,
    batch_id: str,
    *,
    now: datetime | None = None,
    errors: dict[str, Any] | None = None,
) -> bool:
    """``validating → failed`` — validation rejected a line or the batch.

    Also the legal recovery edge for a ``validating`` batch found on a startup
    scan after a crash (spec §6: resume across restarts is an explicit
    non-goal). ``errors`` is the OpenAI-shaped ``{object, data: [...]}``
    envelope; the startup scan passes ``service_restart`` here so a caller
    retrieving the batch sees why it failed.
    """
    extra: dict[str, Any] = {"failed_at": _now(now)}
    if errors is not None:
        extra["errors"] = errors
    return await transition(
        session,
        Batch,
        batch_id,
        from_status="validating",
        to_status="failed",
        now=now,
        **extra,
    )


async def batch_to_finalizing(
    session: AsyncSession,
    batch_id: str,
    *,
    now: datetime | None = None,
) -> bool:
    """``in_progress → finalizing`` — all lines resolved, assembling output/error JSONL."""
    return await transition(
        session,
        Batch,
        batch_id,
        from_status="in_progress",
        to_status="finalizing",
        now=now,
        finalizing_at=_now(now),
    )


async def batch_to_completed(
    session: AsyncSession,
    batch_id: str,
    *,
    now: datetime | None = None,
) -> bool:
    """``finalizing → completed`` — terminal success state, output/error files uploaded."""
    return await transition(
        session,
        Batch,
        batch_id,
        from_status="finalizing",
        to_status="completed",
        now=now,
        completed_at=_now(now),
    )


async def batch_to_cancelling(
    session: AsyncSession,
    batch_id: str,
    *,
    now: datetime | None = None,
) -> bool:
    """``in_progress → cancelling`` — cancel requested mid-dispatch."""
    return await transition(
        session,
        Batch,
        batch_id,
        from_status="in_progress",
        to_status="cancelling",
        now=now,
        cancelling_at=_now(now),
    )


async def batch_to_cancelled(
    session: AsyncSession,
    batch_id: str,
    *,
    now: datetime | None = None,
) -> bool:
    """``cancelling → cancelled`` — terminal cancelled state (remaining pendings flip)."""
    return await transition(
        session,
        Batch,
        batch_id,
        from_status="cancelling",
        to_status="cancelled",
        now=now,
        cancelled_at=_now(now),
    )


async def batch_to_failed_service_restart(
    session: AsyncSession,
    batch_id: str,
    *,
    now: datetime | None = None,
    errors: dict[str, Any] | None = None,
) -> bool:
    """``in_progress → failed`` — startup scan only (spec §3 non-goal: resume-on-restart).

    ``errors`` defaults to a ``service_restart`` envelope when the startup
    scan calls this without an explicit one; pass one explicitly to override
    the message (e.g. a richer reason) while staying on the same legal edge.
    """
    extra: dict[str, Any] = {"failed_at": _now(now)}
    if errors is not None:
        extra["errors"] = errors
    return await transition(
        session,
        Batch,
        batch_id,
        from_status="in_progress",
        to_status="failed",
        now=now,
        **extra,
    )


async def batch_to_expired(
    session: AsyncSession,
    batch_id: str,
    *,
    now: datetime | None = None,
) -> bool:
    """``in_progress → expired`` — periodic sweep found ``expires_at < now``."""
    return await transition(
        session,
        Batch,
        batch_id,
        from_status="in_progress",
        to_status="expired",
        now=now,
        expired_at=_now(now),
    )


async def mark_paused(
    session: AsyncSession,
    batch_id: str,
    *,
    until: datetime,
) -> bool:
    """Set ``paused_until`` without changing status (spec §3 pause).

    The batch remains ``in_progress`` to callers; the scheduler skips batches
    with ``paused_until > now`` and the dispatcher resumes once the 60s window
    recovers (spec §3 step 5). The pause is recorded independently of any
    status guard — a paused batch is by construction ``in_progress`` per spec,
    so this is a plain ``UPDATE … WHERE id=:id`` (not an optimistic status
    guard) returning whether the row exists.
    """
    stmt = update(Batch).where(Batch.id == batch_id).values(paused_until=until)
    result = cast(CursorResult[Any], await session.execute(stmt))
    await session.commit()
    return result.rowcount == 1


async def clear_paused(
    session: AsyncSession,
    batch_id: str,
) -> bool:
    """Clear ``paused_until`` when the batch resumes dispatch (or is cancelled)."""
    stmt = update(Batch).where(Batch.id == batch_id).values(paused_until=None)
    result = cast(CursorResult[Any], await session.execute(stmt))
    await session.commit()
    return result.rowcount == 1


# --- line transitions --------------------------------------------------------


async def claim_pending_line(
    session: AsyncSession,
    batch_id: str,
) -> BatchLine | None:
    """Atomically claim the next ``pending`` line for a batch (spec §3 step 1).

    ``SELECT … FOR UPDATE SKIP LOCKED WHERE batch_id=:id AND status='pending'
    ORDER BY line_no LIMIT 1`` ensures two concurrent workers (or two
    concurrent ``asyncio.gather`` claimers in a test) never pick the same
    line: rows locked by an uncommitted sibling transaction are skipped, not
    blocked. The selected row is then flipped to ``in_progress`` within the
    same transaction so the lock is released with the new status committed,
    making it immediately visible to the next claimant loop iteration.

    Returns ``None`` once no ``pending`` line remains (the dispatcher uses this
    to know the batch is fully dispatched and the finalizer (T13) can run).
    """
    stmt = (
        select(BatchLine)
        .where(BatchLine.batch_id == batch_id, BatchLine.status == "pending")
        .order_by(BatchLine.line_no)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    result = await session.execute(stmt)
    line = result.scalar_one_or_none()
    if line is None:
        await session.commit()
        return None
    line.status = "in_progress"
    await session.commit()
    await session.refresh(line)
    return line


async def find_in_progress_line(
    session: AsyncSession,
    batch_id: str,
) -> BatchLine | None:
    """Find an ``in_progress`` line left behind by a pause (resume case).

    At v1 (single dispatcher process, one batch-task at a time per batch),
    there is at most one such line — the one claimed then abandoned when the
    batch paused due to TPM exhaustion or retry-cap (spec §3.5/§3.8).  On
    resume the worker re-dispatches it from the top of ``dispatch_line``
    (RPS pace → TPM reserve → send).

    Read-only SELECT (no ``FOR UPDATE``): the batch is ``in_progress`` and
    the worker owns it exclusively, so there is no contention to guard
    against.  The state machine forbids ``in_progress → pending`` so the line
    cannot be reset; the only legal exits are ``completed``/``failed``/
    ``cancelled``, all driven by the dispatcher.
    """
    stmt = (
        select(BatchLine)
        .where(BatchLine.batch_id == batch_id, BatchLine.status == "in_progress")
        .order_by(BatchLine.line_no)
        .limit(1)
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def count_unresolved_lines(
    session: AsyncSession,
    batch_id: str,
) -> int:
    """Count ``pending`` + ``in_progress`` lines for a batch.

    The worker calls this after a loop exit to decide whether to finalise
    (zero unresolved → ``finalizing``) or simply return (still paused, lines
    remain).
    """
    stmt = (
        select(func.count())
        .select_from(BatchLine)
        .where(
            BatchLine.batch_id == batch_id,
            BatchLine.status.in_(["pending", "in_progress"]),
        )
    )
    return (await session.execute(stmt)).scalar() or 0


async def line_to_completed(
    session: AsyncSession,
    line_id: str,
    *,
    response: dict[str, Any] | None = None,
) -> bool:
    """``in_progress → completed`` — record the upstream response and finalize the line."""
    values: dict[str, Any] = {}
    if response is not None:
        values["response"] = response
    return await transition(
        session,
        BatchLine,
        line_id,
        from_status="in_progress",
        to_status="completed",
        **values,
    )


async def line_to_failed(
    session: AsyncSession,
    line_id: str,
    *,
    error: dict[str, Any] | None = None,
) -> bool:
    """``in_progress → failed`` — record a line-level error, other lines continue."""
    values: dict[str, Any] = {}
    if error is not None:
        values["error"] = error
    return await transition(
        session,
        BatchLine,
        line_id,
        from_status="in_progress",
        to_status="failed",
        **values,
    )


async def line_to_cancelled(session: AsyncSession, line_id: str) -> bool:
    """``in_progress → cancelled`` — claimed line cancelled mid-flight."""
    return await transition(
        session,
        BatchLine,
        line_id,
        from_status="in_progress",
        to_status="cancelled",
    )


async def cancel_remaining_pending(
    session: AsyncSession,
    batch_id: str,
) -> int:
    """Bulk-flip every still-``pending`` line in a batch to ``cancelled``.

    Called by the cancel endpoint (T11) after the batch itself has been moved
    to ``cancelling``. ``in_progress`` / resolved lines are untouched by this:
    an in-flight line finishes on its own (or is cancelled by the dispatcher
    via ``line_to_cancelled`` once it sees the batch's cancellation flag between
    lines — spec §3 step 10 / T12). Returns the number of lines flipped.
    """
    stmt = (
        update(BatchLine)
        .where(BatchLine.batch_id == batch_id, BatchLine.status == "pending")
        .values(status="cancelled")
        .execution_options(synchronize_session=False)
    )
    result = cast(CursorResult[Any], await session.execute(stmt))
    await session.commit()
    count = result.rowcount or 0
    if count:
        log.info("state.lines_cancelled", batch_id=batch_id, count=count)
    return count


__all__ = [
    "batch_to_cancelled",
    "batch_to_cancelling",
    "batch_to_completed",
    "batch_to_expired",
    "batch_to_failed_service_restart",
    "batch_to_failed_validation",
    "batch_to_finalizing",
    "batch_to_in_progress",
    "cancel_remaining_pending",
    "claim_pending_line",
    "clear_paused",
    "count_unresolved_lines",
    "find_in_progress_line",
    "line_to_cancelled",
    "line_to_completed",
    "line_to_failed",
    "mark_paused",
    "transition",
]
