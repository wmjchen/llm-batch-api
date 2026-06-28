"""Per-key RPS token-bucket and TPM sliding-window limiters (spec §3, §6; plan T8).

Two independent per-key buckets live in the single dispatcher process (spec §8
in-memory singletons; multi-process scaling is an explicit non-goal):

  * ``RpsLimiter`` — a strict **min inter-request interval** gate. The
    interval is ``ceil(1000 / rps)`` milliseconds per spec §6's sub-second
    pacing recipe; under load, ``acquire()`` holds the coroutine until at
    least that much wall time has elapsed since the previous acquisition, then
    returns. RPS exhaustion is a **pace** (hold the slot and the line), never
    a pause — the worker keeps its slot while pacing (spec §3.4).

  * ``TpmLimiter`` — a true **60-second sliding window** kept in a
    ``deque`` of (timestamp, Reservation) entries. ``reserve(n)`` purges
    entries older than 60s, sums the rest, and:
      - **rejects** (returns a ``pause`` signal) when ``current + n > tpm``,
        *without* appending the reservation — a failed reserve never poisons
        the future window;
      - **accepts** otherwise, appending a fresh ``Reservation`` that the
        dispatcher hands back to ``reconcile`` once the response arrives.

Reserve-then-reconcile (spec §6)
--------------------------------
TPM budgeting happens *before* send; the real ``usage.total_tokens`` arrives
*after*. So ``reserve()`` records an **estimate** (from ``tokencount.py``);
``reconcile(reservation, actual)`` later mutates the reservation's token count
in place:

  - if ``actual is None`` (no ``usage`` field on the upstream response), the
    estimate stays — we keep the pre-send reservation as-is,
  - if ``actual`` is provided, ``reservation.tokens = actual``. Because the
    reservation object itself lives in the deque, the sliding-window sum
    automatically reflects the corrected cost. No double-debit.

If the reservation has *expired out of the window* before reconcile runs
(response arrived after the 60s window slid past), mutating its `tokens` is
harmless — it's no longer in the deque, so the window sum ignores it. We
don't back-fill a new entry: the upstream's 60-second budget for that window
already included the (estimated) spend at send time, and rolling the
calculation forward to subsequent windows would double-count.

Clock injection
---------------
The code under test must not call ``time.time()`` / ``asyncio.sleep``
directly (spec §6 testing requirements). ``Clock`` is the injectable port;
``SystemClock`` is the runtime impl. Tests inject a deterministic clock that
progresses on demand, so RPS pacing, TPM window-sliding, and ``paused_until``
are all observable without real time.
"""

from __future__ import annotations

import asyncio
import math
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

import structlog

log = structlog.get_logger(__name__)


# Clock port -----------------------------------------------------------------


class Clock(Protocol):
    """Injectable time/sleep port — see module docstring for rationale."""

    def now(self) -> datetime:
        """Current time as a tz-aware UTC datetime."""
        ...

    async def sleep(self, seconds: float) -> None:
        """Asynchronously wait at least ``seconds`` of wall-clock time."""
        ...


class SystemClock:
    """Runtime clock backed by ``datetime.utcnow`` and ``asyncio.sleep``.

    Returns tz-aware datetimes (``timezone.utc``) so subtraction across a DST
    fold (a non-issue on UTC servers but defensive for tests that might pin
    a local tz) is well-defined. ``sleep`` is a thin wrapper so tests can
    monkey-patch a single seam if they ever need to (they typically inject a
    different ``Clock`` instance instead).
    """

    @staticmethod
    def now() -> datetime:
        return datetime.now(UTC)

    @staticmethod
    async def sleep(seconds: float) -> None:
        await asyncio.sleep(seconds)


# Reservation handle ---------------------------------------------------------


@dataclass
class Reservation:
    """Opaque handle returned by ``TpmLimiter.reserve``.

    Stored **by reference** in the limiter's sliding-window deque, so
    ``reconcile()`` mutates ``tokens`` in place and the next window sum
    observes the corrected value without re-deriving identity. ``dropped``
    is set by the limiter when the entry is purged from the window so
    ``reconcile`` can detect the late-response case without keeping any
    parallel lookup structure around.
    """

    tokens: int
    ts: datetime
    dropped: bool = False


# RPS limiter ----------------------------------------------------------------


class RpsLimiter:
    """Strict minimum inter-request interval gate, per upstream API key.

    Holds the caller until at least ``ceil(1000 / rps)`` milliseconds have
    elapsed since the previous accepted ``acquire``. RPS pacing keeps the
    worker slot held (spec §3.4) — unlike a TPM pause, the worker waits out
    the hold rather than yielding back to the scheduler to dispatch another
    line.

    Concurrency: an ``asyncio.Lock`` serializes ``acquire`` calls so two
    simultaneous acquirers observe strictly increasing inter-acquire times.
    Without the lock, two coroutines could both read the same ``last_at`` and
    both hold for a short interval, doubling the observed rate. With the
    lock, the second waits for the first's hold to finish, then computes its
    own delay relative to the freshly-updated ``last_at``.
    """

    def __init__(self, rps: float, clock: Clock) -> None:
        if rps <= 0:
            raise ValueError(f"rps must be > 0, got {rps!r}")
        self._rps = rps
        # ceil(1000 / rps) ms — the documented sub-second pacing recipe (spec
        # §6). ``ceil`` (not round) so the upstream never observes MORE than
        # rps; rounding down would silently over-pace the opposite direction
        # and risk a racy upstream 429 at the boundary.
        self._min_interval = timedelta(milliseconds=math.ceil(1000.0 / rps))
        self._clock = clock
        self._last_at: datetime | None = None
        self._lock = asyncio.Lock()

    def available_in(self) -> timedelta:
        """Time until the next ``acquire`` can return without holding.

        Returns ``timedelta(0)`` if a send is already eligible. Pure
        observation — does NOT acquire. Tests use this to assert pacing
        progress without consuming a slot.
        """
        if self._last_at is None:
            return timedelta(0)
        elapsed = self._clock.now() - self._last_at
        remaining = self._min_interval - elapsed
        return max(remaining, timedelta(0))

    async def acquire(self) -> None:
        """Wait until at least ``_min_interval`` has passed since the last
        accepted acquire, then mark this acquire as the new ``last_at``."""
        async with self._lock:
            now = self._clock.now()
            if self._last_at is None:
                self._last_at = now
                return
            elapsed = now - self._last_at
            remaining = self._min_interval - elapsed
            if remaining > timedelta(0):
                await self._clock.sleep(remaining.total_seconds())
                # Re-read time after the sleep: a deterministic test clock may
                # advance by exactly ``remaining``, but a real clock may have
                # moved further while we waited. Pin to the post-sleep reading
                # so the next acquirer computes its interval against reality.
                self._last_at = self._clock.now()
            else:
                self._last_at = now


# TPM limiter ----------------------------------------------------------------


@dataclass
class TpmResult:
    """Outcome of ``TpmLimiter.reserve``.

    ``ok=True`` carries the live ``Reservation`` the caller will hand back to
    ``reconcile`` post-response. ``ok=False`` is the **pause** signal — the
    batch must set ``paused_until = now + 60s`` and release the worker slot
    per spec §3.5; ``retry_after`` is informational (how long until the
    window has room for ``n``) so tests can assert against it, but the
    dispatcher hardcodes +60s as the spec mandates.

    Total-pause, not partial: we do not enter a partial-reservation state
    in which ``ok=False`` consumes any window budget. A failed reserve is a
    complete no-op on the deque.
    """

    ok: bool
    reservation: Reservation | None = None
    retry_after: timedelta | None = None


class TpmLimiter:
    """60-second sliding-window TPM budget, per upstream API key.

    * **reserve(n)** — purges entries older than 60s, sums the rest, returns
      ``TpmResult(ok=True, reservation=…)`` if there is room for ``n``
      tokens (the reservation is appended atomically), otherwise
      ``TpmResult(ok=False, retry_after=…)``. A failed reserve **does not**
      append a zero-count placeholder — the deque remains exactly as it was
      so a later, retried reserve sees the same starting window.

    * **reconcile(reservation, actual)** — replaces the reservation's tokens
      with ``actual`` when present, otherwise no-op. Mutates the live
      reservation in place: it lives in the deque by reference.

    Concurrency: every mutating call is under an ``asyncio.Lock`` so two
    concurrent reserve() calls cannot both pass the sum-check and overspend;
    the second acquirer re-reads the sum after the first releases the lock.
    """

    _WINDOW = timedelta(seconds=60)

    def __init__(self, tpm: int, clock: Clock) -> None:
        if tpm <= 0:
            raise ValueError(f"tpm must be > 0, got {tpm!r}")
        self._tpm = tpm
        self._clock = clock
        self._window: deque[Reservation] = deque()
        self._lock = asyncio.Lock()

    def _purge(self) -> None:
        """Drop reservations older than 60s from the head of the deque.

        Entries are appended in time order (reserve() always reads
        ``clock.now()`` and holds the lock between reads), so the deque is
        monotonically non-decreasing on ``ts``. We can stop at the first
        entry still inside the window — no scan of the whole deque needed.
        """
        cutoff = self._clock.now() - self._WINDOW
        while self._window and self._window[0].ts < cutoff:
            dropped = self._window.popleft()
            dropped.dropped = True

    def _sum(self) -> int:
        return sum(r.tokens for r in self._window)

    def available(self) -> int:
        """Tokens free in the current 60s window (post-purge)."""
        return self._tpm - self._sum()

    def _retry_after_for(self, n: int) -> timedelta:
        """Time until at least ``n`` tokens have slid out of the window.

        Walks the deque forward, dropping head entries' contributions; the
        first moment at which the residual sum drops to ``<= tpm - n`` is
        the wall-clock time the wait reaches. Returns the spec-mandated
        maximum (60s) if no entry slides early enough — T12 will hardcode
        ``+60s`` anyway, but the field lets tests assert determinism.
        """
        if n <= self._tpm:
            residual = self._sum()
            for r in self._window:
                if residual - r.tokens <= self._tpm - n:
                    return r.ts + self._WINDOW - self._clock.now()
                residual -= r.tokens
        return self._WINDOW

    async def reserve(self, n: int) -> TpmResult:
        """Reserve ``n`` tokens against the 60s window.

        Mutates state only on success; on a **pause** signal the window
        deque is left untouched. Returns:
          - ``ok=True, reservation=<Reservation>`` on success,
          - ``ok=False, retry_after=<timedelta>`` when ``current+n > tpm``.

        A zero-token reserve is a valid call: it appends a 0-count entry
        (invisible to the window sum) and returns a handle so ``reconcile``
        has something to mutate — and it runs the purge so any observation
        following a ``reserve(0)`` sees a freshly-slid window.
        """
        if n < 0:
            raise ValueError(f"cannot reserve negative tokens: {n!r}")
        async with self._lock:
            self._purge()
            current = self._sum()
            if current + n > self._tpm:
                return TpmResult(
                    ok=False,
                    retry_after=self._retry_after_for(n),
                )
            res = Reservation(tokens=n, ts=self._clock.now())
            self._window.append(res)
            return TpmResult(ok=True, reservation=res)

    async def reconcile(self, reservation: Reservation, actual: int | None) -> None:
        """Replace the reservation's pre-send estimate with real usage.

        - ``actual is None``: keep the estimate (no mutation). Spec §6:
          "if usage is absent, keep the estimate".
        - ``actual is not None``: overwrite ``reservation.tokens`` in place.
          If the reservation has *dropped out* of the window (response
          arrived > 60s after send), the in-place mutation is a no-op for
          the window sum — we don't back-fill a fresh entry; the original
          window already counted the (estimated) spend.

        Reconcile is also under the lock so a concurrent ``reserve`` cannot
        observe a transient half-update; the actual write itself is one
        attribute set, but locking keeps the protocol uniform.
        """
        if actual is None:
            return
        if actual < 0:
            # Defensive: an upstream reporting negative usage is broken; we
            # do not want a negative entry to silently widen future headroom.
            log.warning("limiter.tpm.negative_usage", actual=actual)
            return
        async with self._lock:
            reservation.tokens = actual


# Registry + module singletons ----------------------------------------------


class LimiterRegistry:
    """Holds one ``(RpsLimiter, TpmLimiter)`` pair per ``(provider, key_index)``.

    Keyed on the **declared** index of the key in its provider list — not on
    the raw ``SecretStr`` value — so two providers sharing a credential never
    silently merge into one bucket (which would under-count both budgets).
    The registry is constructed once at startup with a ``Clock`` and looked
    up by ``(provider_name, key_index)``; limiters are built lazily on first
    use so a key that never resolves in a given run doesn't spend a queued
    syscall on limb construction.
    """

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._limiters: dict[tuple[str, int], tuple[RpsLimiter, TpmLimiter]] = {}

    def for_key(self, provider: str, key_index: int, rps: float, tpm: int) -> tuple[
        RpsLimiter, TpmLimiter
    ]:
        """Return (creating if needed) the limiter pair for a given key slot."""
        k = (provider, key_index)
        pair = self._limiters.get(k)
        if pair is None:
            pair = (RpsLimiter(rps, self._clock), TpmLimiter(tpm, self._clock))
            self._limiters[k] = pair
        return pair

    def known_keys(self) -> list[tuple[str, int]]:
        """Ordered list of key slots that have been asked for at least once."""
        return sorted(self._limiters)


_limiters: LimiterRegistry | None = None


def set_limiters(registry: LimiterRegistry) -> None:
    """Install the process-wide limiter registry (called from app lifespan)."""
    global _limiters
    _limiters = registry


def get_limiters() -> LimiterRegistry:
    """Return the process-wide limiter registry.

    Mirrors ``providers.get_registry``: same lifecycle, same single-process
    assumption (spec §8). Tests inject their own clock-backed instance via
    direct assignment rather than monkey-patching.
    """
    if _limiters is None:
        raise RuntimeError(
            "limiter registry not initialized; call set_limiters() at startup"
        )
    return _limiters


__all__ = [
    "Clock",
    "LimiterRegistry",
    "Reservation",
    "RpsLimiter",
    "SystemClock",
    "TpmLimiter",
    "TpmResult",
    "get_limiters",
    "set_limiters",
]