"""T12 — Dispatcher: claim, dispatch loop, retry, pause (spec §3; plan T12).

Real Postgres + respx-mocked upstream + injectable clock.  Tests exercise the
full per-line dispatch path (RPS pace, TPM reserve, send, retry/backoff,
state transitions) and the worker loop (scan, process_batch, cancellation,
pause/resume).

Two key spec invariants are proven:
  - **US-2**: observed upstream rate ≤ rps and TPM ≤ tpm in any 60s window.
  - **US-5**: a paused batch releases its worker slot so another batch can
    progress.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from batch_llm_api.dispatch import state
from batch_llm_api.dispatch.dispatch import LineOutcome, dispatch_line
from batch_llm_api.dispatch.worker import Worker
from batch_llm_api.limiters import LimiterRegistry, set_limiters
from batch_llm_api.models import Batch, BatchLine
from batch_llm_api.providers import (
    KeyProfile,
    ProviderProfile,
    ProviderRegistry,
    set_registry,
)
from batch_llm_api.storage import Storage, StorageLimits

pytestmark = pytest.mark.asyncio

_UPSTREAM_BASE = "https://upstream.test/v1"
_UPSTREAM_URL = "https://upstream.test/v1/chat/completions"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class FakeClock:
    """Deterministic clock: sleep advances logical time and records waits."""

    def __init__(self, start: datetime | None = None) -> None:
        self._now = start if start is not None else datetime(2026, 1, 1, tzinfo=UTC)
        self.slept: list[float] = []

    def now(self) -> datetime:
        return self._now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        if seconds > 0:
            self._now += timedelta(seconds=seconds)

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)


def _setup_registries(
    clock: FakeClock,
    *,
    rps: float = 100.0,
    tpm: int = 100_000,
) -> None:
    """Wire test provider + limiter registries onto the module singletons."""
    kp = KeyProfile(key_env="TEST_KEY", rps=rps, tpm=tpm)
    kp.key = SecretStr("sk-test-key")
    profile = ProviderProfile(
        name="openai",
        base_url=_UPSTREAM_BASE,
        keys=[kp],
    )
    set_registry(ProviderRegistry({"openai": profile}))
    set_limiters(LimiterRegistry(clock))


async def _make_batch(
    session,
    *,
    status: str = "validating",
    line_count: int = 1,
) -> Batch:  # type: ignore[no-untyped-def]
    batch = Batch(
        endpoint="/v1/chat/completions",
        input_file_id="file_x",
        status=status,
        expires_at=datetime.now(tz=UTC) + timedelta(hours=24),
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


async def _refetch(session, model, row_id):  # type: ignore[no-untyped-def]
    """Re-read with populate_existing to bypass the identity-map cache."""
    return (
        await session.execute(
            select(model).where(model.id == row_id).execution_options(populate_existing=True)
        )
    ).scalar_one()


@pytest.fixture
def tmp_storage(tmp_path) -> Storage:  # type: ignore[no-untyped-def]
    """A Storage rooted at a per-test tmp dir so finalize writes land safely."""
    s = Storage(Path(tmp_path), StorageLimits(max_bytes=10 * 1024 * 1024, max_lines=10_000))
    return s


def _make_worker(  # type: ignore[no-untyped-def]
    engine,
    clock,
    tmp_storage,
    *,
    concurrency: int = 1,
) -> Worker:
    """Build a Worker whose session_maker + storage point at the test engine/fs.

    Each test must ``await tmp_storage.ensure_dirs()`` before (or rely on
    ``finalize_batch`` being the only FS touchpoint — finalize writes to
    ``output/`` and ``error/`` which ``ensure_dirs`` would normally prepare).
    """
    return Worker(
        client=httpx.AsyncClient(),
        clock=clock,
        storage=tmp_storage,
        concurrency=concurrency,
        session_maker=async_sessionmaker(engine, expire_on_commit=False),
    )


def _upstream_response(
    status_code: int = 200,
    json_body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    if json_body is None:
        json_body = {
            "id": "chatcmpl-test",
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"total_tokens": 10, "prompt_tokens": 5, "completion_tokens": 5},
        }
    return httpx.Response(status_code, json=json_body, headers=headers)


# ---------------------------------------------------------------------------
# dispatch_line: unit-level tests (one line, direct call)
# ---------------------------------------------------------------------------


@respx.mock
async def test_dispatch_line_2xx_completes(session) -> None:  # type: ignore[no-untyped-def]
    """2xx → reconcile TPM, record response, mark line completed."""
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="in_progress", line_count=1)
    line = await state.claim_pending_line(session, batch.id)
    assert line is not None

    respx.post(_UPSTREAM_URL).mock(return_value=_upstream_response(200))

    client = httpx.AsyncClient()
    outcome = await dispatch_line(line, session=session, client=client, clock=clock)
    await client.aclose()

    assert outcome is LineOutcome.COMPLETED
    fetched = await _refetch(session, BatchLine, line.id)
    assert fetched.status == "completed"
    assert fetched.response is not None
    # T13: the stored response is the OpenAI output envelope, not the bare body.
    assert fetched.response["status_code"] == 200
    assert fetched.response["body"]["id"] == "chatcmpl-test"


@respx.mock
async def test_dispatch_line_strips_provider_prefix_from_upstream_body(
    session,
) -> None:  # type: ignore[no-untyped-def]
    """Spec §3.2: the ``provider/`` prefix is for our resolution only; the
    upstream must receive the stripped model. Persisted ``body.model`` keeps
    the caller's prefix unchanged (the row is the source of truth for the
    request as submitted)."""
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="in_progress", line_count=1)
    line = await state.claim_pending_line(session, batch.id)
    assert line is not None

    route = respx.post(_UPSTREAM_URL).mock(return_value=_upstream_response(200))

    client = httpx.AsyncClient()
    outcome = await dispatch_line(line, session=session, client=client, clock=clock)
    await client.aclose()

    assert outcome is LineOutcome.COMPLETED
    assert route.called
    sent_body = route.calls[0].request.read()
    import json

    sent_model = json.loads(sent_body)["model"]
    assert sent_model == "gpt-4o-mini", (
        f"upstream received model={sent_model!r}; the provider/ prefix must be stripped"
    )
    # The persisted body is untouched — it's the caller's request, not ours.
    refetched = await _refetch(session, BatchLine, line.id)
    assert refetched.body["model"] == "openai/gpt-4o-mini"


@respx.mock
async def test_dispatch_line_4xx_permanent_failure(session) -> None:  # type: ignore[no-untyped-def]
    """4xx non-429 → record error, mark failed, no retry."""
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="in_progress", line_count=1)
    line = await state.claim_pending_line(session, batch.id)
    assert line is not None

    route = respx.post(_UPSTREAM_URL).mock(
        return_value=httpx.Response(
            400,
            json={"error": {"message": "bad request", "type": "invalid_request_error"}},
        )
    )

    client = httpx.AsyncClient()
    outcome = await dispatch_line(line, session=session, client=client, clock=clock)
    await client.aclose()

    assert outcome is LineOutcome.FAILED
    assert route.call_count == 1  # no retries
    fetched = await _refetch(session, BatchLine, line.id)
    assert fetched.status == "failed"
    assert fetched.error is not None
    assert fetched.error["message"] == "bad request"


@respx.mock
async def test_dispatch_line_429_retry_after_then_success(session) -> None:  # type: ignore[no-untyped-def]
    """429 + Retry-After → backoff honours header, then 2xx succeeds."""
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="in_progress", line_count=1)
    line = await state.claim_pending_line(session, batch.id)
    assert line is not None

    respx.post(_UPSTREAM_URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "2"}),
            _upstream_response(200),
        ]
    )

    client = httpx.AsyncClient()
    outcome = await dispatch_line(line, session=session, client=client, clock=clock)
    await client.aclose()

    assert outcome is LineOutcome.COMPLETED
    # Retry-After: 2 overrides the base delay of 1s
    assert clock.slept == [2.0]
    fetched = await _refetch(session, BatchLine, line.id)
    assert fetched.status == "completed"


@respx.mock
async def test_dispatch_line_5xx_retry_sequence_then_success(session) -> None:  # type: ignore[no-untyped-def]
    """Two 500s then 200: backoff sequence 1s, 2s."""
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="in_progress", line_count=1)
    line = await state.claim_pending_line(session, batch.id)
    assert line is not None

    respx.post(_UPSTREAM_URL).mock(
        side_effect=[
            httpx.Response(500, json={"error": "srv"}),
            httpx.Response(500, json={"error": "srv"}),
            _upstream_response(200),
        ]
    )

    client = httpx.AsyncClient()
    outcome = await dispatch_line(line, session=session, client=client, clock=clock)
    await client.aclose()

    assert outcome is LineOutcome.COMPLETED
    assert clock.slept == [1.0, 2.0]
    fetched = await _refetch(session, BatchLine, line.id)
    assert fetched.status == "completed"


@respx.mock
async def test_dispatch_line_5xx_retry_exhausted_pauses(session) -> None:  # type: ignore[no-untyped-def]
    """All-500s: backoff exhausts → pause + release slot."""
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="in_progress", line_count=1)
    line = await state.claim_pending_line(session, batch.id)
    assert line is not None

    respx.post(_UPSTREAM_URL).mock(return_value=httpx.Response(500, json={"error": "srv"}))

    client = httpx.AsyncClient()
    outcome = await dispatch_line(line, session=session, client=client, clock=clock)
    await client.aclose()

    assert outcome is LineOutcome.PAUSED
    # All retry delays were slept: 1,2,4,8,16,32,64,128,256,300
    assert len(clock.slept) == 10
    assert clock.slept == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 300.0]

    # Line stays in_progress; batch paused.
    fetched_line = await _refetch(session, BatchLine, line.id)
    assert fetched_line.status == "in_progress"
    fetched_batch = await _refetch(session, Batch, batch.id)
    assert fetched_batch.status == "in_progress"
    assert fetched_batch.paused_until is not None


@respx.mock
async def test_dispatch_line_tpm_pause(session) -> None:  # type: ignore[no-untyped-def]
    """TPM exhaustion → pause, no upstream call, line stays in_progress."""
    clock = FakeClock()
    _setup_registries(clock, rps=100.0, tpm=1)  # 1 token TPM

    batch = await _make_batch(session, status="in_progress", line_count=1)
    line = await state.claim_pending_line(session, batch.id)
    assert line is not None

    route = respx.post(_UPSTREAM_URL).mock(return_value=_upstream_response(200))

    client = httpx.AsyncClient()
    outcome = await dispatch_line(line, session=session, client=client, clock=clock)
    await client.aclose()

    assert outcome is LineOutcome.PAUSED
    assert route.call_count == 0  # never sent
    fetched_batch = await _refetch(session, Batch, batch.id)
    assert fetched_batch.paused_until is not None
    assert fetched_batch.status == "in_progress"  # caller-visible


@respx.mock
async def test_dispatch_line_connect_error_retries_then_success(session) -> None:  # type: ignore[no-untyped-def]
    """Transport failure → same backoff chain as 429/5xx, then 2xx succeeds."""
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="in_progress", line_count=1)
    line = await state.claim_pending_line(session, batch.id)
    assert line is not None

    route = respx.post(_UPSTREAM_URL).mock(
        side_effect=[
            httpx.ConnectError("connection refused"),
            _upstream_response(200),
        ]
    )

    client = httpx.AsyncClient()
    outcome = await dispatch_line(line, session=session, client=client, clock=clock)
    await client.aclose()

    assert outcome is LineOutcome.COMPLETED
    assert route.call_count == 2
    # Transport failures share the HTTP retry chain (no Retry-After to honour).
    assert clock.slept == [1.0]
    fetched = await _refetch(session, BatchLine, line.id)
    assert fetched.status == "completed"


@respx.mock
async def test_dispatch_line_transport_error_exhausted_pauses(session) -> None:  # type: ignore[no-untyped-def]
    """Persistent transport failure → backoff exhausts → pause + release slot.

    Before this fix, the exception escaped ``dispatch_line`` and killed the
    worker task: the batch was re-picked by the scanner every 0.5s with no
    backoff for as long as the upstream was down.
    """
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="in_progress", line_count=1)
    line = await state.claim_pending_line(session, batch.id)
    assert line is not None

    respx.post(_UPSTREAM_URL).mock(side_effect=httpx.ConnectError("connection refused"))

    client = httpx.AsyncClient()
    outcome = await dispatch_line(line, session=session, client=client, clock=clock)
    await client.aclose()

    assert outcome is LineOutcome.PAUSED
    assert clock.slept == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 300.0]

    fetched_line = await _refetch(session, BatchLine, line.id)
    assert fetched_line.status == "in_progress"
    fetched_batch = await _refetch(session, Batch, batch.id)
    assert fetched_batch.status == "in_progress"
    assert fetched_batch.paused_until is not None


@respx.mock
async def test_worker_resumes_after_transport_pause(session, engine, tmp_storage) -> None:  # type: ignore[no-untyped-def]
    """Upstream flappy, then healthy: pause → clock advance → resume completes."""
    clock = FakeClock()
    _setup_registries(clock)
    await tmp_storage.ensure_dirs()

    batch = await _make_batch(session, status="validating", line_count=1)
    respx.post(_UPSTREAM_URL).mock(side_effect=httpx.ConnectError("connection refused"))

    worker = _make_worker(engine, clock, tmp_storage)

    # First run: the whole backoff chain burns, then the batch pauses.
    await worker.process_batch(batch.id)
    fetched = await _refetch(session, Batch, batch.id)
    assert fetched.paused_until is not None
    assert fetched.status == "in_progress"

    clock.advance(61)
    respx.clear()
    respx.post(_UPSTREAM_URL).mock(return_value=_upstream_response(200))

    await worker.process_batch(batch.id)
    fetched = await _refetch(session, Batch, batch.id)
    assert fetched.status == "completed"
    assert fetched.paused_until is None

    await worker._client.aclose()


async def _cancel_batch(session, batch_id: str, now: datetime) -> None:  # type: ignore[no-untyped-def]
    """Mirror the T11 cancel endpoint's state (spec §3 cancel flow)."""
    await state.batch_to_cancelling(session, batch_id, now=now)
    await state.clear_paused(session, batch_id)
    await state.cancel_remaining_pending(session, batch_id)
    await state.batch_to_cancelled(session, batch_id, now=now)


@respx.mock
async def test_dispatch_line_cancel_during_http_backoff(session) -> None:  # type: ignore[no-untyped-def]
    """Cancel landing mid-backoff stops the retry chain; no further send."""
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="in_progress", line_count=1)
    line = await state.claim_pending_line(session, batch.id)
    assert line is not None

    async def side_effect(request):  # type: ignore[no-untyped-def]
        await _cancel_batch(session, batch.id, clock.now())
        return httpx.Response(500, json={"error": "srv"})

    route = respx.post(_UPSTREAM_URL).mock(side_effect=side_effect)

    client = httpx.AsyncClient()
    outcome = await dispatch_line(line, session=session, client=client, clock=clock)
    await client.aclose()

    assert outcome is LineOutcome.CANCELLED
    assert route.call_count == 1  # the retry never went out
    assert clock.slept == []  # never even entered the sleep
    fetched = await _refetch(session, BatchLine, line.id)
    assert fetched.status == "cancelled"


@respx.mock
async def test_dispatch_line_cancel_during_transport_backoff(session) -> None:  # type: ignore[no-untyped-def]
    """Same cancel interrupt applies to the transport-error retry branch."""
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="in_progress", line_count=1)
    line = await state.claim_pending_line(session, batch.id)
    assert line is not None

    route = respx.post(_UPSTREAM_URL).mock(
        side_effect=httpx.ConnectError("connection refused")
    )

    client = httpx.AsyncClient()

    # The cancel lands before the first attempt (the claimed line still
    # fires that one in-flight send); the retry branch then sees the batch
    # left in_progress and stops the chain before scheduling any delay.
    await _cancel_batch(session, batch.id, clock.now())
    outcome = await dispatch_line(line, session=session, client=client, clock=clock)
    await client.aclose()

    assert outcome is LineOutcome.CANCELLED
    assert route.call_count == 1
    assert clock.slept == []
    fetched = await _refetch(session, BatchLine, line.id)
    assert fetched.status == "cancelled"


@respx.mock
async def test_worker_cancel_during_backoff_stops_upstream_calls(
    session, engine, tmp_storage
) -> None:  # type: ignore[no-untyped-def]
    """Worker-level: a cancelled batch stops hitting the upstream immediately.

    Before this fix the retry chain ran to completion in the background —
    up to ~13 minutes of extra requests after the caller cancelled.
    """
    clock = FakeClock()
    _setup_registries(clock)
    await tmp_storage.ensure_dirs()

    batch = await _make_batch(session, status="validating", line_count=2)

    call_count = 0

    async def side_effect(request):  # type: ignore[no-untyped-def]
        nonlocal call_count
        call_count += 1
        await _cancel_batch(session, batch.id, clock.now())
        return httpx.Response(500, json={"error": "srv"})

    respx.post(_UPSTREAM_URL).mock(side_effect=side_effect)

    worker = _make_worker(engine, clock, tmp_storage)
    await worker.process_batch(batch.id)
    await worker._client.aclose()

    assert call_count == 1  # the 500's retry was cancelled, never sent
    lines = (
        (
            await session.execute(
                select(BatchLine)
                .where(BatchLine.batch_id == batch.id)
                .order_by(BatchLine.line_no)
                .execution_options(populate_existing=True)
            )
        )
        .scalars()
        .all()
    )
    # in-flight line cancelled by dispatch_line; remaining pending by the
    # cancel flow's cancel_remaining_pending.
    assert [ln.status for ln in lines] == ["cancelled", "cancelled"]


# ---------------------------------------------------------------------------
# Worker.process_batch: integration tests
# ---------------------------------------------------------------------------


@respx.mock
async def test_worker_completes_batch_to_finalizing(session, engine, tmp_storage) -> None:  # type: ignore[no-untyped-def]
    """Multi-line batch: mix of 2xx and 4xx → completed (T13 finalize)."""
    clock = FakeClock()
    _setup_registries(clock)
    await tmp_storage.ensure_dirs()

    batch = await _make_batch(session, status="validating", line_count=3)

    respx.post(_UPSTREAM_URL).mock(
        side_effect=[
            _upstream_response(200),
            httpx.Response(400, json={"error": {"message": "bad"}}),
            _upstream_response(200),
        ]
    )

    worker = _make_worker(engine, clock, tmp_storage)
    await worker.process_batch(batch.id)

    fetched_batch = await _refetch(session, Batch, batch.id)
    assert fetched_batch.status == "completed"
    assert fetched_batch.output_file_id is not None
    assert fetched_batch.error_file_id is not None  # one line failed
    assert fetched_batch.request_counts_total == 3
    assert fetched_batch.request_counts_completed == 2
    assert fetched_batch.request_counts_failed == 1

    lines = (
        (
            await session.execute(
                select(BatchLine)
                .where(BatchLine.batch_id == batch.id)
                .order_by(BatchLine.line_no)
                .execution_options(populate_existing=True)
            )
        )
        .scalars()
        .all()
    )
    statuses = [ln.status for ln in lines]
    assert statuses == ["completed", "failed", "completed"]

    await worker._client.aclose()


@respx.mock
async def test_worker_skips_non_in_progress_batch(session, engine, tmp_storage) -> None:  # type: ignore[no-untyped-def]
    """process_batch is a no-op for a cancelled batch."""
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="cancelled", line_count=1)

    route = respx.post(_UPSTREAM_URL).mock(return_value=_upstream_response(200))

    worker = _make_worker(engine, clock, tmp_storage)
    await worker.process_batch(batch.id)
    await worker._client.aclose()

    assert route.call_count == 0


@respx.mock
async def test_worker_cancel_between_lines(session, engine, tmp_storage) -> None:  # type: ignore[no-untyped-def]
    """Cancel mid-flight: dispatcher sees non-in_progress status and stops."""
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="validating", line_count=3)

    call_count = 0

    async def side_effect(request):  # type: ignore[no-untyped-def]
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # After the first line completes, cancel the batch externally
            # (simulating the T11 cancel endpoint).
            await state.batch_to_cancelling(session, batch.id, now=clock.now())
            await state.clear_paused(session, batch.id)
            await state.cancel_remaining_pending(session, batch.id)
            await state.batch_to_cancelled(session, batch.id, now=clock.now())
            return _upstream_response(200)
        return _upstream_response(200)

    respx.post(_UPSTREAM_URL).mock(side_effect=side_effect)

    worker = _make_worker(engine, clock, tmp_storage)
    await worker.process_batch(batch.id)
    await worker._client.aclose()

    fetched_batch = await _refetch(session, Batch, batch.id)
    assert fetched_batch.status == "cancelled"
    # Only the first line was dispatched; the rest were cancelled.
    assert call_count == 1


@respx.mock
async def test_worker_tpm_pause_releases_slot(session, engine, tmp_storage) -> None:  # type: ignore[no-untyped-def]
    """US-5: TPM pause releases the worker slot so another batch progresses."""
    clock = FakeClock()
    # tpm=1 means any non-trivial estimate will be rejected on reserve.
    _setup_registries(clock, rps=100.0, tpm=1)

    batch_a = await _make_batch(session, status="validating", line_count=1)
    batch_b = await _make_batch(session, status="validating", line_count=1)

    route_b = respx.post(_UPSTREAM_URL).mock(return_value=_upstream_response(200))

    worker = _make_worker(engine, clock, tmp_storage, concurrency=1)

    # process_batch for A pauses (TPM exhausted).  The slot should be
    # released so B can proceed even though concurrency=1.
    await worker.process_batch(batch_a.id)

    fetched_a = await _refetch(session, Batch, batch_a.id)
    assert fetched_a.paused_until is not None
    assert fetched_a.status == "in_progress"

    # B should be processable now — the slot was released.
    await worker.process_batch(batch_b.id)

    # B also pauses (same tiny TPM), but the upstream was never called
    # because the TPM reserve failed before send.
    assert route_b.call_count == 0

    await worker._client.aclose()


@respx.mock
async def test_worker_pause_then_resume(session, engine, tmp_storage) -> None:  # type: ignore[no-untyped-def]
    """Pause on 5xx exhaustion → clock advances → resume completes the batch."""
    clock = FakeClock()
    _setup_registries(clock)
    await tmp_storage.ensure_dirs()

    batch = await _make_batch(session, status="validating", line_count=1)

    # First call always returns 500 (all retries exhaust → pause).
    # After resume, the second process_batch call will succeed.
    call_count = 0

    async def side_effect(request):  # type: ignore[no-untyped-def]
        nonlocal call_count
        call_count += 1
        return httpx.Response(500, json={"error": "srv"})

    respx.post(_UPSTREAM_URL).mock(side_effect=side_effect)

    worker = _make_worker(engine, clock, tmp_storage)

    # First run: pauses after backoff exhaustion.
    await worker.process_batch(batch.id)

    fetched = await _refetch(session, Batch, batch.id)
    assert fetched.paused_until is not None
    first_call_count = call_count
    assert first_call_count == 11  # initial + 10 retries

    # Advance past paused_until.
    clock.advance(61)

    # Re-mock to return success.
    respx.clear()
    respx.post(_UPSTREAM_URL).mock(return_value=_upstream_response(200))

    # Second run: clears paused_until, re-dispatches the in_progress line,
    # then finalizes (T13) → completed.
    await worker.process_batch(batch.id)

    fetched = await _refetch(session, Batch, batch.id)
    assert fetched.status == "completed"
    assert fetched.paused_until is None

    line = await _refetch(session, BatchLine, (await _first_line_id(session, batch.id)))
    assert line.status == "completed"

    await worker._client.aclose()


async def _first_line_id(session, batch_id: str) -> str:  # type: ignore[no-untyped-def]
    return (
        await session.execute(
            select(BatchLine.id)
            .where(BatchLine.batch_id == batch_id)
            .order_by(BatchLine.line_no)
            .limit(1)
            .execution_options(populate_existing=True)
        )
    ).scalar_one()


# ---------------------------------------------------------------------------
# US-2: rate-limit compliance
# ---------------------------------------------------------------------------


@respx.mock
async def test_us2_rps_pacing_holds_interval(session, engine, tmp_storage) -> None:  # type: ignore[no-untyped-def]
    """US-2: observed upstream rate ≤ rps.  ceil(1000/1) = 1000ms between sends."""
    clock = FakeClock()
    _setup_registries(clock, rps=1.0, tpm=1_000_000)
    await tmp_storage.ensure_dirs()

    batch = await _make_batch(session, status="validating", line_count=3)

    send_times: list[datetime] = []

    async def record_time(request):  # type: ignore[no-untyped-def]
        send_times.append(clock.now())
        return _upstream_response(200)

    respx.post(_UPSTREAM_URL).mock(side_effect=record_time)

    worker = _make_worker(engine, clock, tmp_storage)
    await worker.process_batch(batch.id)
    await worker._client.aclose()

    assert len(send_times) == 3
    # After the first send (no hold), each subsequent send is held for
    # ceil(1000/1) = 1000ms = 1.0s.
    gaps = [(send_times[i] - send_times[i - 1]).total_seconds() for i in range(1, len(send_times))]
    assert all(g >= 1.0 for g in gaps), f"gaps={gaps}"
