"""Rate limiters & TPM sliding window (limiters.py) — plan T8.

Two injectable-clock unit suites:

  * ``RpsLimiter`` — spec §6 sub-second pacing: minimum inter-request interval
    ``ceil(1000 / rps)`` ms enforced as an asyncio hold before send. RPS
    exhaustion **paces** (holds the worker slot); a series of back-to-back
    acquires must each wait exactly the min interval after the first.

  * ``TpmLimiter`` — true 60s sliding window (spec §6 reserve-then-reconcile):
    ``reserve(n)`` accepts/rejects atomically; **a failed reserve is a no-op
    on the deque** (no zero-count placeholder poisoning future windows);
    ``reconcile(reservation, usage)`` replaces the estimate in place, or
    leaves it when ``usage is None``; a reservation that aged out of the
    window before reconcile is silently a no-op on the live sum.

Plus the ``LimiterRegistry`` identity contract (one bucket per
``(provider, key_index)``), the singleton ``set_/get_limiters`` accessor
contract, and a concurrency test proving the sum-check holds under
``asyncio.gather`` (spec §6 testing requirement).
"""

from __future__ import annotations

import asyncio
import math
from datetime import UTC, datetime, timedelta

import pytest

from batch_llm_api.limiters import (
    LimiterRegistry,
    RpsLimiter,
    SystemClock,
    TpmLimiter,
    get_limiters,
    set_limiters,
)

# --- injectable clock -------------------------------------------------------


class FakeClock:
    """Deterministic clock: ``sleep`` advances the logical clock and records
    the awaited duration so a test can assert how long a limiter held.

    ``advance`` is a separate seam for tests that want to simulate wall time
    passing *without* going through ``sleep`` — purge/sliding-window tests use
    it to slide the clock past reservation timestamps without exercising the
    RPS pacing path.
    """

    def __init__(self, start: datetime | None = None) -> None:
        self._now = start if start is not None else datetime(2026, 1, 1, tzinfo=UTC)
        self.slept: list[float] = []

    def now(self) -> datetime:
        return self._now

    async def sleep(self, seconds: float) -> None:
        # Negative or zero sleeps are recorded but don't move the clock; a real
        # asyncio.sleep(0) is a yield point so this also keeps determinism.
        self.slept.append(seconds)
        if seconds > 0:
            self._now += timedelta(seconds=seconds)

    def advance(self, seconds: float) -> None:
        """Advance wall time without recording a sleep (test-only seam)."""
        self._now += timedelta(seconds=seconds)


# --- RpsLimiter -------------------------------------------------------------


def test_rps_min_interval_uses_ceil_formula() -> None:
    # rps=0.83 → ceil(1000/0.83) = 1205 ms.
    clock = FakeClock()
    lim = RpsLimiter(rps=0.83, clock=clock)
    assert lim._min_interval == timedelta(milliseconds=1205)


@pytest.mark.asyncio
async def test_rps_first_acquire_does_not_hold() -> None:
    clock = FakeClock()
    lim = RpsLimiter(rps=1.0, clock=clock)
    await lim.acquire()
    # First acquire has no prior to space against — should not sleep.
    assert clock.slept == []
    # Right after acquire, the next acquire must wait the full min interval.
    assert lim.available_in() == timedelta(seconds=1)


@pytest.mark.asyncio
async def test_rps_holds_min_interval_between_back_to_back_acquires() -> None:
    clock = FakeClock()
    lim = RpsLimiter(rps=0.83, clock=clock)  # 1205 ms interval
    await lim.acquire()
    # Three more immediate acquires — each must hold exactly 1.205s.
    await lim.acquire()
    await lim.acquire()
    await lim.acquire()
    assert clock.slept == [1.205, 1.205, 1.205]


@pytest.mark.asyncio
async def test_rps_skips_hold_when_enough_time_already_passed() -> None:
    clock = FakeClock()
    lim = RpsLimiter(rps=1.0, clock=clock)  # 1s interval
    await lim.acquire()
    clock.advance(2.0)  # more than the 1s min interval
    await lim.acquire()
    # No hold needed: enough wall time already elapsed.
    assert clock.slept == []
    # And the next immediate acquire holds the full 1s again.
    await lim.acquire()
    assert clock.slept == [1.0]


@pytest.mark.asyncio
async def test_rps_partial_wait_completes_remaining_interval() -> None:
    clock = FakeClock()
    lim = RpsLimiter(rps=1.0, clock=clock)  # 1s interval
    await lim.acquire()
    clock.advance(0.4)  # 0.4s elapsed → 0.6s remaining
    await lim.acquire()
    assert clock.slept == [pytest.approx(0.6)]


@pytest.mark.asyncio
async def test_rps_concurrent_acquires_serialize_under_lock() -> None:
    # Two simultaneous acquires must NOT both read the same ``last_at`` and
    # both return immediately; the lock serializes them so the second holds
    # the full min interval after the first.
    clock = FakeClock()
    lim = RpsLimiter(rps=1.0, clock=clock)  # 1s
    await asyncio.gather(lim.acquire(), lim.acquire())
    # First acquire: no sleep. Second acquire: held 1s.
    assert clock.slept == [1.0]


@pytest.mark.asyncio
async def test_rps_obserable_rate_under_load_never_exceeds_rps() -> None:
    """Spec §3.4 caller-visible guarantee: observed rate ≤ rps.

    Five acquires in tight succession with rps=2.0 (interval = 500ms) must
    inter-arrive at ≥500ms. The clock's awaited durations are the inter-
    arrival gaps (since each await is the gap from the previous last_at), so
    asserting each is exactly 0.5s asserts the rate held.
    """
    clock = FakeClock()
    lim = RpsLimiter(rps=2.0, clock=clock)  # 500 ms
    for _ in range(5):
        await lim.acquire()
    # First acquire: 0. Next 4: each 0.5s.
    assert clock.slept == [0.5, 0.5, 0.5, 0.5]


def test_rps_invalid_rps_raises() -> None:
    clock = FakeClock()
    with pytest.raises(ValueError, match="rps"):
        RpsLimiter(rps=0, clock=clock)


# --- TpmLimiter: reserve / pause / reconcile -------------------------------


@pytest.mark.asyncio
async def test_tpm_reserve_succeeds_under_budget() -> None:
    clock = FakeClock()
    lim = TpmLimiter(tpm=1000, clock=clock)
    res = await lim.reserve(100)
    assert res.ok is True
    assert res.reservation is not None
    assert res.reservation.tokens == 100
    assert lim.available() == 900


@pytest.mark.asyncio
async def test_tpm_reserve_pause_signal_does_not_poison_window() -> None:
    """A failed reserve must leave the deque untouched so a later, retried
    reserve sees the identical starting window (spec §6 / §3.5 total-pause).
    """
    clock = FakeClock()
    lim = TpmLimiter(tpm=100, clock=clock)
    await lim.reserve(80)
    res = await lim.reserve(30)  # 80 + 30 = 110 > 100
    assert res.ok is False
    assert res.reservation is None
    assert res.retry_after is not None
    # Window must still hold exactly 80 reserved — failed reserve mutated
    # nothing.
    assert lim.available() == 20
    assert isinstance(res.retry_after, timedelta)


@pytest.mark.asyncio
async def test_tpm_reserve_at_exact_boundary_succeeds() -> None:
    """Reserving up to exactly tpm is allowed; only `tpm + 1` pauses."""
    clock = FakeClock()
    lim = TpmLimiter(tpm=100, clock=clock)
    res = await lim.reserve(100)
    assert res.ok is True
    assert res.reservation is not None
    res2 = await lim.reserve(1)
    assert res2.ok is False


@pytest.mark.asyncio
async def test_tpm_reconcile_replaces_estimate_with_actual_usage() -> None:
    clock = FakeClock()
    lim = TpmLimiter(tpm=1000, clock=clock)
    res = await lim.reserve(100)
    assert res.reservation is not None
    assert lim.available() == 900
    # Reconcile with the real usage: window must now reflect actual, not the
    # pre-send estimate.
    await lim.reconcile(res.reservation, actual=250)
    assert lim.available() == 750
    # And the underlying reservation reflects the new count.
    assert res.reservation.tokens == 250


@pytest.mark.asyncio
async def test_tpm_reconcile_none_keeps_estimate() -> None:
    """Spec §6: if usage is absent, keep the estimate (no double-debit)."""
    clock = FakeClock()
    lim = TpmLimiter(tpm=1000, clock=clock)
    res = await lim.reserve(100)
    assert res.reservation is not None
    await lim.reconcile(res.reservation, actual=None)
    assert lim.available() == 900
    assert res.reservation.tokens == 100


@pytest.mark.asyncio
async def test_tpm_reconcile_dropped_reservation_is_noop_on_window() -> None:
    """Response arrived after its reservation slid out of the 60s window —
    the in-place mutation is harmless to the live window sum (we do not
    back-fill a new entry; spec §6 says the original window already counted
    the estimate)."""
    clock = FakeClock()
    lim = TpmLimiter(tpm=1000, clock=clock)
    res = await lim.reserve(100)
    # Slide past the 60s window, then trigger a purge via reserve(0) so the
    # observation below sees the slid window (available() itself doesn't
    # purge — only mutating calls do).
    clock.advance(61)
    await lim.reserve(0)
    assert lim.available() == 1000  # reservation aged out
    # Reconcile now — must not change the window sum.
    await lim.reconcile(res.reservation, actual=400)
    assert lim.available() == 1000
    # But the reservation itself was still mutated (harmless; used by tests).
    assert res.reservation.tokens == 400
    assert res.reservation.dropped is True


# --- TpmLimiter: sliding window -------------------------------------------


@pytest.mark.asyncio
async def test_tpm_window_purges_entries_older_than_60s() -> None:
    clock = FakeClock()
    lim = TpmLimiter(tpm=1000, clock=clock)
    await lim.reserve(100)
    clock.advance(30)
    await lim.reserve(200)
    assert lim.available() == 700
    # Slide past the first reservation, but keep the second in-window.
    clock.advance(31)  # now 61s after the first, 31s after the second
    # Trigger a purge by reserving again.
    res = await lim.reserve(50)
    assert res.ok is True
    # First reservation dropped; second (200) + new (50) remain.
    assert lim.available() == 1000 - 200 - 50


@pytest.mark.asyncio
async def test_tpm_window_budget_recovers_after_slide() -> None:
    """Spec §6 testing requirement: limiter must observe the 60s window
    sliding; budget recovers when an old entry expires."""
    clock = FakeClock()
    lim = TpmLimiter(tpm=100, clock=clock)
    res = await lim.reserve(100)
    assert res.ok is True
    over = await lim.reserve(1)
    assert over.ok is False
    clock.advance(61)
    recovered = await lim.reserve(100)
    assert recovered.ok is True


# --- TpmLimiter: concurrency ---------------------------------------------


@pytest.mark.asyncio
async def test_tpm_concurrent_reserves_cannot_overspend() -> None:
    """Spec §6 testing requirement: state-machine-style concurrency test for
    the limiter. 50 simultaneous reserves for 50 tokens each against a tpm=1000
    limiter must admit exactly the budget-appropriate reservations (floor of
    1000/50 = 20), not 50.
    """
    clock = FakeClock()
    lim = TpmLimiter(tpm=1000, clock=clock)
    results = await asyncio.gather(*[lim.reserve(50) for _ in range(50)])
    accepted = [r for r in results if r.ok]
    rejected = [r for r in results if not r.ok]
    # 20 admits x 50 = 1000 tokens used exactly; the remaining 30 pause.
    assert len(accepted) == 20
    assert len(rejected) == 30
    assert lim.available() == 0


# --- TpmLimiter: edge cases ---------------------------------------------


@pytest.mark.asyncio
async def test_tpm_reserve_zero_returns_reservation_without_appending() -> None:
    """A zero-reserve still yields a handle for reconcile symmetry, but
    contributes nothing to the window sum."""
    clock = FakeClock()
    lim = TpmLimiter(tpm=100, clock=clock)
    res = await lim.reserve(0)
    assert res.ok is True
    assert res.reservation is not None
    # No entries in the deque: the limiter's whole budget is still available.
    assert lim.available() == 100


@pytest.mark.asyncio
async def test_tpm_reconcile_negative_usage_rejected() -> None:
    """Upstream reporting negative usage is broken; we refuse to widen
    future headroom with a negative entry."""
    clock = FakeClock()
    lim = TpmLimiter(tpm=100, clock=clock)
    res = await lim.reserve(20)
    assert res.reservation is not None
    await lim.reconcile(res.reservation, actual=-5)
    # No change to the reservation.
    assert res.reservation.tokens == 20
    assert lim.available() == 80


def test_tpm_invalid_tpm_raises() -> None:
    with pytest.raises(ValueError, match="tpm"):
        TpmLimiter(tpm=0, clock=FakeClock())


# --- LimiterRegistry ---------------------------------------------------


def test_registry_keys_by_provider_and_index() -> None:
    """Identity contract: one bucket per (provider, key_index). Two providers
    sharing the same raw key value must NOT merge into one bucket, which
    would under-count both budgets (we key on the declared slot, not the
    secret value)."""
    clock = FakeClock()
    reg = LimiterRegistry(clock)
    p1a = reg.for_key("mistral", 0, rps=1.0, tpm=100)
    p1b = reg.for_key("mistral", 0, rps=99.0, tpm=999)  # same slot → same buckets
    assert p1a is p1b
    # Same provider, different key index → different bucket.
    p2 = reg.for_key("mistral", 1, rps=1.0, tpm=100)
    assert p2 is not p1a
    # Different provider, even with index 0 → different bucket.
    p3 = reg.for_key("openai", 0, rps=1.0, tpm=100)
    assert p3 is not p1a
    assert reg.known_keys() == [("mistral", 0), ("mistral", 1), ("openai", 0)]


def test_registry_uses_injected_clock_consistently() -> None:
    clock = FakeClock()
    reg = LimiterRegistry(clock)
    rps, tpm = reg.for_key("p", 0, rps=2.0, tpm=50)
    assert rps._clock is clock
    assert tpm._clock is clock


def test_registry_limiters_inherit_provider_budget() -> None:
    reg = LimiterRegistry(FakeClock())
    rps, tpm = reg.for_key("openai", 0, rps=0.83, tpm=25000)
    assert rps._rps == 0.83
    assert math.isclose(
        rps._min_interval.total_seconds() * 1000, math.ceil(1000 / 0.83)
    )
    assert tpm._tpm == 25000


# --- Singleton accessor contract ----------------------------------------


def test_get_limiters_before_set_raises() -> None:
    # Clear any singleton set by an earlier test in the same session.
    from batch_llm_api import limiters as mod
    mod._limiters = None
    with pytest.raises(RuntimeError, match="not initialized"):
        get_limiters()


def test_set_get_limiters_round_trip() -> None:
    from batch_llm_api import limiters as mod
    reg = LimiterRegistry(FakeClock())
    set_limiters(reg)
    assert get_limiters() is reg
    # Clean up so other tests don't see our singleton.
    mod._limiters = None


# --- SystemClock smoke (cheap; just ensures no import/contract drift) ---


def test_system_clock_returns_utc_aware_datetime() -> None:
    now = SystemClock.now()
    assert now.tzinfo is not None
    # Comparing tzinfo to UTC's offset is enough; the class may wrap
    # datetime.timezone.utc or datetime.UTC depending on py version.
    assert now.utcoffset() == timedelta(0)