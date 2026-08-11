"""Batch dispatcher worker: scan → claim batch → dispatch lines (spec §3; plan T12).

A single ``Worker`` instance is spawned in the app lifespan (``main.py``).
It runs a poll loop that finds batches needing work — ``validating`` (never
picked up) or ``in_progress`` with ``paused_until`` elapsed — and spawns a
per-batch asyncio task bounded by ``WORKER_CONCURRENCY`` (spec §8).

Each per-batch task (``process_batch``) loops over the batch's lines:
  1. Cancellation check (re-read batch status between lines).
  2. Claim the next ``pending`` line (``FOR UPDATE SKIP LOCKED``) or pick up
     an ``in_progress`` line left by a pause.
  3. Hand the line to ``dispatch_line`` (RPS pace, TPM reserve, send, retry).
  4. ``PAUSED`` → release the slot (``paused_until = now + 60s``).
  5. All lines resolved → ``batch_to_finalizing`` (T13 assembles output/error
     JSONL and transitions to ``completed``).

The poll loop is an interim scheduler; T14 replaces it with a proper
scheduler that also handles expiry sweep + startup scan.  Keeping it as a
separate ``_scan_once`` method makes that swap clean.
"""

from __future__ import annotations

import asyncio

import httpx
import structlog
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from batch_llm_api.config import settings
from batch_llm_api.dispatch import state
from batch_llm_api.dispatch.dispatch import LineOutcome, dispatch_line
from batch_llm_api.dispatch.finalize import finalize_batch
from batch_llm_api.limiters import Clock
from batch_llm_api.models import Batch
from batch_llm_api.storage import Storage

log = structlog.get_logger(__name__)

# Poll interval when no work is found.  T14 will replace the poll with a
# proper scheduler; the value is short enough for responsive tests without
# hammering Postgres in production.
_POLL_INTERVAL = 0.5


class Worker:
    """Long-running dispatcher that processes batches.

    Constructed in ``main.py`` lifespan with the shared httpx client and the
    process-wide ``Clock``.  ``run()`` is the entrypoint task; ``stop()``
    signals graceful shutdown.

    The ``_in_flight`` set prevents the scan from re-dispatching a batch
    that already has a worker task running.  Because the scan loop is a
    single coroutine, the check-and-add is atomic within the event loop —
    no lock is needed.
    """

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        clock: Clock,
        storage: Storage,
        concurrency: int | None = None,
        session_maker: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self._client = client
        self._clock = clock
        self._storage = storage
        self._semaphore = asyncio.Semaphore(concurrency or settings.worker_concurrency)
        self._in_flight: set[str] = set()
        self._tasks: set[asyncio.Task[None]] = set()
        self._running = True
        # Lazily resolved from ``batch_llm_api.db`` on first use so the test
        # override of ``db.async_session_maker`` lands before the Worker
        # captures it.  Tests can also inject explicitly via this parameter.
        self._session_maker = session_maker

    async def run(self) -> None:
        """Main poll loop — find batches, spawn processing tasks."""
        while self._running:
            batch_id = await self._scan_once()
            if batch_id is None:
                await self._clock.sleep(_POLL_INTERVAL)
                continue
            self._in_flight.add(batch_id)
            await self._semaphore.acquire()
            task = asyncio.create_task(self._process_with_slot(batch_id))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def stop(self) -> None:
        """Signal the poll loop to exit after the next iteration."""
        self._running = False

    def _get_session_maker(self) -> async_sessionmaker[AsyncSession]:
        """Return the injected session maker or lazily fall back to the
        module-level one from ``batch_llm_api.db``.

        Lazy import so tests that patch ``db.async_session_maker`` (or pass
        their own via the constructor) are picked up.
        """
        if self._session_maker is not None:
            return self._session_maker
        from batch_llm_api.db import async_session_maker

        return async_session_maker

    # ------------------------------------------------------------------ #

    async def _scan_once(self) -> str | None:
        """Find one batch that needs dispatch.

        Criteria (spec §3):
          - ``status = 'validating'`` (never picked up), OR
          - ``status = 'in_progress'`` AND ``paused_until`` is unset or past.
        Excludes batches already being processed (``_in_flight``).
        """
        now = self._clock.now()
        async with self._get_session_maker()() as session:
            stmt = (
                select(Batch.id)
                .where(
                    or_(
                        Batch.status == "validating",
                        (
                            (Batch.status == "in_progress")
                            & or_(
                                Batch.paused_until.is_(None),
                                Batch.paused_until <= now,
                            )
                        ),
                    )
                )
                .order_by(Batch.created_at)
            )
            if self._in_flight:
                stmt = stmt.where(Batch.id.notin_(self._in_flight))
            stmt = stmt.limit(1)
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    # ------------------------------------------------------------------ #

    async def _process_with_slot(self, batch_id: str) -> None:
        """Wrap ``process_batch`` with slot release + error logging."""
        try:
            await self.process_batch(batch_id)
        except Exception:
            log.exception("worker.batch_failed", batch_id=batch_id)
        finally:
            self._in_flight.discard(batch_id)
            self._semaphore.release()

    async def process_batch(self, batch_id: str) -> None:
        """Dispatch every line in a batch until done, paused, or cancelled.

        This is ``async`` and public so tests can invoke it directly without
        running the poll loop — pass a batch_id and assert outcomes.
        """
        async with self._get_session_maker()() as session:
            batch = await session.get(Batch, batch_id)
            if batch is None:
                return

            if batch.status == "validating":
                ok = await state.batch_to_in_progress(
                    session,
                    batch_id,
                    now=self._clock.now(),
                )
                if not ok:
                    return  # another worker raced us
            elif batch.status != "in_progress":
                return  # cancelled / expired / failed — nothing to do

            # Clear pause bookkeeping on (re)entry.
            if batch.paused_until is not None:
                await state.clear_paused(session, batch_id)

            await self._dispatch_loop(session, batch_id)

    async def _dispatch_loop(
        self,
        session: AsyncSession,
        batch_id: str,
    ) -> None:
        """Inner loop: claim → dispatch → repeat until exhausted or paused."""
        while True:
            # Cancellation / expiry check between lines (spec §3 step 9-10 /
            # T11 cancel).  Re-read status with populate_existing so the
            # identity map cache (stale under expire_on_commit=False) doesn't
            # mask a concurrent cancel.
            current = await session.scalar(
                select(Batch.status)
                .where(Batch.id == batch_id)
                .execution_options(populate_existing=True)
            )
            if current != "in_progress":
                log.info(
                    "worker.batch_status_changed",
                    batch_id=batch_id,
                    status=current,
                )
                return

            # Claim next pending line, or pick up an in_progress one from
            # a previous pause (spec §3.5 resume).
            line = await state.claim_pending_line(session, batch_id)
            if line is None:
                line = await state.find_in_progress_line(session, batch_id)
            if line is None:
                # All lines resolved → finalise (T13): assemble output/error
                # JSONL, insert file rows, transition → completed.
                await state.batch_to_finalizing(
                    session,
                    batch_id,
                    now=self._clock.now(),
                )
                log.info("worker.batch_finalizing", batch_id=batch_id)
                await finalize_batch(session, batch_id, self._storage, now=self._clock.now())
                return

            outcome = await dispatch_line(
                line,
                session=session,
                client=self._client,
                clock=self._clock,
            )

            if outcome is LineOutcome.PAUSED:
                # Slot released; scheduler resumes when paused_until passes.
                return
            if outcome is LineOutcome.CANCELLED:
                # The batch left in_progress mid-backoff; the claimed line
                # was already flipped to cancelled by dispatch_line.
                return
            # COMPLETED or FAILED → loop continues to the next line.


__all__ = ["Worker"]
