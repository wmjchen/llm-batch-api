"""Expiry sweep + startup scan (spec §3, §6; plan T14).

Two responsibilities, one module:

  * **Startup scan** (``startup_scan``) — runs **once** on app boot, before
    the dispatcher ``Worker`` starts (``main.py`` lifespan orders it).  A
    crash mid-flight can leave batches in non-terminal states; resume across
    restarts is an explicit non-goal (spec §6), so the scan drives each
    non-terminal batch to a terminal state via the *legal* state-machine edge
    for its status — never by fabricating an illegal transition:

      - ``validating``  → ``failed`` (service_restart) — the batch was never
        picked up by the dispatcher; failing it beats silently dispatching a
        batch the caller may have given up on.
      - ``in_progress`` → ``failed`` (service_restart) — the spec's literal
        "in-flight batches marked failed with error.code='service_restart'".
      - ``finalizing``  → recover via ``finalize.finalize_batch`` (T13).  The
        batch was mid-assembly when the crash hit; T13 is idempotent (a
        pre-check no-ops an already-``completed`` row, and a mid-finish
        ``finalizing`` batch reassembles from ``batch_lines`` and reaches
        ``completed``).
      - ``cancelling``  → ``cancelled`` — complete the in-flight cancel
        (spec §6: ``cancelling → cancelled`` is the legal edge).
      - terminal (``completed``/``failed``/``expired``/``cancelled``) —
        untouched.

  * **Expiry sweep** (``run``) — a periodic asyncio task that transitions
    overdue ``in_progress`` batches → ``expired`` when ``expires_at < now``
    (spec §6: a periodic sweep transitions overdue ``in_progress`` batches →
    ``expired``).  Expiry takes precedence over pause: a paused batch
    (``paused_until > now``) whose 24h window closed must still expire —
    callers see ``expired``, not an indefinitely-paused ``in_progress``.

The scan is the interim scheduler's missing piece; T14 replaces the worker's
``_scan_once`` poll with this module only for the two bounded concerns
(startup recovery + expiry).  The worker keeps its poll loop for batch
pickup — that's the dispatcher's job, not the scheduler's.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from batch_llm_api.dispatch import state
from batch_llm_api.dispatch.finalize import finalize_batch
from batch_llm_api.limiters import Clock
from batch_llm_api.models import Batch
from batch_llm_api.storage import Storage

log = structlog.get_logger(__name__)

# Periodic expiry-sweep cadence. Short enough to be responsive in tests without
# hammering Postgres in production; the value is a polling interval, not the
# expiry deadline (which is governed by ``expires_at`` via the injectable
# clock, so tests are deterministic regardless of this value).
_SWEEP_INTERVAL = 60.0

# Non-terminal batch statuses the startup scan must recover. Terminal
# statuses are excluded by the WHERE clause rather than handled here.
_NON_TERMINAL_STATUSES: tuple[str, ...] = (
    "validating",
    "in_progress",
    "finalizing",
    "cancelling",
)

_SERVICE_RESTART_ERRORS: dict[str, Any] = {
    "object": "list",
    "data": [
        {
            "code": "service_restart",
            "message": (
                "Batch was interrupted by a service restart; resume across "
                "restarts is not supported (spec §6)."
            ),
        }
    ],
}


class Scheduler:
    """Periodic expiry sweep + one-shot startup scan.

    Constructed in ``main.py`` lifespan with the shared ``Clock`` and
    ``Storage`` (the same instances the ``Worker`` sees).
    ``startup_scan()`` is awaited before the worker starts; ``run()`` is
    spawned as a long-running task alongside the worker and stopped in the
    lifespan's ``finally``.
    """

    def __init__(
        self,
        *,
        clock: Clock,
        storage: Storage,
        session_maker: async_sessionmaker[AsyncSession] | None = None,
        sweep_interval: float = _SWEEP_INTERVAL,
    ) -> None:
        self._clock = clock
        self._storage = storage
        self._sweep_interval = sweep_interval
        self._running = True
        # Lazily resolved from ``batch_llm_api.db`` so a test override of
        # ``db.async_session_maker`` lands before the Scheduler captures it.
        # Mirrors ``Worker._get_session_maker``.
        self._session_maker = session_maker

    def _get_session_maker(self) -> async_sessionmaker[AsyncSession]:
        if self._session_maker is not None:
            return self._session_maker
        from batch_llm_api.db import async_session_maker

        return async_session_maker

    # ------------------------------------------------------------------ #
    # Startup scan (one-shot, runs before Worker.run)
    # ------------------------------------------------------------------ #

    async def startup_scan(self) -> None:
        """Recover non-terminal batches left by a crash (spec §6 service_restart).

        Drives each non-terminal batch to a terminal state via its *legal*
        state-machine edge — never fabricates an illegal transition. Runs in
        its own session and processes one batch per transition so a single
        failure (e.g. a corrupt ``finalizing`` batch) is logged and skipped
        rather than aborting recovery of the rest.
        """
        recovered = 0
        async with self._get_session_maker()() as session:
            stmt = (
                select(Batch.id, Batch.status)
                .where(Batch.status.in_(_NON_TERMINAL_STATUSES))
                .order_by(Batch.created_at)
            )
            result = await session.execute(stmt)
            rows = result.all()

        if not rows:
            log.info("scheduler.startup_scan_clean")
            return

        log.info("scheduler.startup_scan_begin", count=len(rows))
        now = self._clock.now()
        for batch_id, status in rows:
            try:
                await self._recover_one(batch_id, status, now=now)
                recovered += 1
            except Exception:
                # One bad row must not abort the whole scan — log and move on
                # so the service still boots and the rest are recovered.
                log.exception("scheduler.startup_scan_row_failed", batch_id=batch_id, status=status)
        log.info("scheduler.startup_scan_done", recovered=recovered, total=len(rows))

    async def _recover_one(self, batch_id: str, status: str, *, now: datetime) -> None:
        """Drive one non-terminal batch to a terminal state via its legal edge."""
        async with self._get_session_maker()() as session:
            if status == "in_progress":
                await state.batch_to_failed_service_restart(
                    session, batch_id, now=now, errors=_SERVICE_RESTART_ERRORS
                )
            elif status == "validating":
                await state.batch_to_failed_validation(
                    session, batch_id, now=now, errors=_SERVICE_RESTART_ERRORS
                )
            elif status == "finalizing":
                # T13 is idempotent: completes a mid-finish batch, no-ops an
                # already-completed one. Reuse it rather than fabricating a
                # (illegal) ``finalizing → failed`` edge.
                await finalize_batch(session, batch_id, self._storage, now=now)
            elif status == "cancelling":
                await state.batch_to_cancelled(session, batch_id, now=now)
            # _NON_TERMINAL_STATUSES is exhaustive over the if/elif; no else.

    # ------------------------------------------------------------------ #
    # Expiry sweep (periodic, runs alongside Worker.run)
    # ------------------------------------------------------------------ #

    async def run(self) -> None:
        """Poll loop: transition overdue ``in_progress`` batches → ``expired``."""
        while self._running:
            await self._sweep_once()
            await self._clock.sleep(self._sweep_interval)

    async def stop(self) -> None:
        """Signal the sweep loop to exit after the next iteration."""
        self._running = False

    async def _sweep_once(self) -> int:
        """Expire every ``in_progress`` batch past its ``expires_at``.

        Expiry takes precedence over pause (spec §6): a paused batch
        (``paused_until > now``) whose 24h window closed still expires.  The
        guarded ``batch_to_expired`` handles the race against a worker that
        just picked the batch up: 0 rows updated means someone else moved the
        state first, which we log and move on.

        The SELECT and transition calls share one session; each
        ``batch_to_expired`` (via ``transition``) commits its own transaction
        so the guard is durable and visible to a worker that races the sweep.
        """
        now = self._clock.now()
        expired = 0
        async with self._get_session_maker()() as session:
            stmt = (
                select(Batch.id)
                .where(
                    Batch.status == "in_progress",
                    Batch.expires_at.is_not(None),
                    Batch.expires_at < now,
                )
                .order_by(Batch.created_at)
            )
            result = await session.execute(stmt)
            overdue_ids = list(result.scalars().all())

            if not overdue_ids:
                return 0

            for batch_id in overdue_ids:
                ok = await state.batch_to_expired(session, batch_id, now=now)
                if ok:
                    expired += 1
                    log.info("scheduler.batch_expired", batch_id=batch_id)
        return expired


__all__ = ["Scheduler"]
