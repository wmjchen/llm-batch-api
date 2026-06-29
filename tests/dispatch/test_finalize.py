"""T13 — Finalizing & output/error file assembly (spec §3 step 10; plan T13).

Real Postgres + respx-mocked upstream + tmp-backed Storage.  Exercises both
the direct ``finalize_batch`` call (unit-ish, given an already-resolved batch)
and the worker end-to-end flow (dispatch → finalize → ``completed``).

Verifies the spec/AC contract:
  - output JSONL rows are OpenAI-shaped and matched for ``custom_id``;
  - ``client.files.content(output_file_id)`` returns the bytes (exercised
    here via ``storage.read_bytes`` since the API+SDK round-trip is T16);
  - ``request_counts`` is accurate;
  - status ``completed`` on success;
  - error file present iff any line failed.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from batch_llm_api.dispatch import state
from batch_llm_api.dispatch.finalize import finalize_batch
from batch_llm_api.dispatch.worker import Worker
from batch_llm_api.limiters import LimiterRegistry, set_limiters
from batch_llm_api.models import Batch, BatchLine, FileObject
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
    """Deterministic clock: sleep advances logical time, no wall dependency."""

    def __init__(self, start: datetime | None = None) -> None:
        self._now = start if start is not None else datetime(2026, 1, 1, tzinfo=UTC)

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


def _setup_registries(
    clock: FakeClock,
    *,
    rps: float = 100.0,
    tpm: int = 100_000,
) -> None:
    kp = KeyProfile(key_env="TEST_KEY", rps=rps, tpm=tpm)
    kp.key = SecretStr("sk-test-key")
    profile = ProviderProfile(name="openai", base_url=_UPSTREAM_BASE, keys=[kp])
    set_registry(ProviderRegistry({"openai": profile}))
    set_limiters(LimiterRegistry(clock))


def _upstream_response(
    status_code: int = 200,
    json_body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    if json_body is None:
        json_body = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"total_tokens": 10, "prompt_tokens": 5, "completion_tokens": 5},
        }
    return httpx.Response(status_code, json=json_body, headers=headers)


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
    return (
        await session.execute(
            select(model).where(model.id == row_id).execution_options(populate_existing=True)
        )
    ).scalar_one()


def _make_worker(engine, clock, tmp_storage):  # type: ignore[no-untyped-def]
    return Worker(
        client=httpx.AsyncClient(),
        clock=clock,
        storage=tmp_storage,
        session_maker=async_sessionmaker(engine, expire_on_commit=False),
    )


async def _claim_all(session, batch_id: str) -> list[BatchLine]:  # type: ignore[no-untyped-def]
    """Claim every pending line via the state machine so transition guards work.

    The finalize unit-tests set up resolved lines directly (rather than
    dispatching them through the worker); the state machine requires
    ``pending → in_progress`` before ``in_progress → completed|failed``, so
    we claim each line the way the dispatcher would.
    """
    claimed: list[BatchLine] = []
    while True:
        ln = await state.claim_pending_line(session, batch_id)
        if ln is None:
            break
        claimed.append(ln)
    return claimed


async def _read_jsonl(storage: Storage, file_id: str, kind: str) -> list[dict]:  # type: ignore[no-untyped-def]
    """Slurp a JSONL file (test-only — small batches) into parsed dicts."""
    out: list[dict] = []
    async for line in storage.read_lines(file_id, kind):  # type: ignore[arg-type]
        if line:
            out.append(json.loads(line))
    return out


# ---------------------------------------------------------------------------
# finalize_batch unit tests (resolved lines, direct call)
# ---------------------------------------------------------------------------


async def test_finalize_all_completed(session, engine, tmp_storage) -> None:  # type: ignore[no-untyped-def]
    """All-completed N=3 → output file with 3 lines, no error file, counts 3/3/0."""
    await tmp_storage.ensure_dirs()
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="in_progress", line_count=3)

    # Mark every line completed with an OpenAI-shaped response envelope so
    # finalize has something to project into the output JSONL.
    lines = await _claim_all(session, batch.id)
    for ln in lines:
        await state.line_to_completed(
            session,
            ln.id,
            response={
                "status_code": 200,
                "request_id": f"req_{ln.line_no}",
                "body": {
                    "id": f"chatcmpl-{ln.line_no}",
                    "object": "chat.completion",
                    "choices": [{"message": {"content": f"answer-{ln.line_no}"}}],
                },
            },
        )

    await state.batch_to_finalizing(session, batch.id, now=clock.now())
    await finalize_batch(session, batch.id, tmp_storage, now=clock.now())

    fetched = await _refetch(session, Batch, batch.id)
    assert fetched.status == "completed"
    assert fetched.output_file_id is not None
    assert fetched.error_file_id is None  # no failures
    assert fetched.request_counts_total == 3
    assert fetched.request_counts_completed == 3
    assert fetched.request_counts_failed == 0

    # Output file: 3 OpenAI-shaped lines, echoed custom_id + response body.
    out_rows = await _read_jsonl(tmp_storage, fetched.output_file_id, "output")
    assert len(out_rows) == 3
    for i, row in enumerate(out_rows):
        assert row["id"].startswith("batch_req_")
        assert row["custom_id"] == f"req-{i}"
        assert row["response"]["status_code"] == 200
        assert row["response"]["request_id"] == f"req_{i}"
        assert row["response"]["body"]["id"] == f"chatcmpl-{i}"
        assert row["error"] is None

    # The output file is retrievable via the files table (US-1 parity).
    file_row = await session.get(FileObject, fetched.output_file_id)
    assert file_row is not None
    assert file_row.purpose == "batch_output"
    assert file_row.status == "processed"
    assert file_row.content_path is not None
    # No error file row should exist.
    err_rows = (
        (await session.execute(select(FileObject).where(FileObject.purpose == "batch_error")))
        .scalars()
        .all()
    )
    assert err_rows == []


async def test_finalize_mixed_completed_failed(session, engine, tmp_storage) -> None:  # type: ignore[no-untyped-def]
    """2 completed + 1 failed → output has 2 lines, error has 1 line, counts 3/2/1."""
    await tmp_storage.ensure_dirs()
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="in_progress", line_count=3)
    lines = await _claim_all(session, batch.id)
    # Lines 0, 2 succeed; line 1 fails.
    await state.line_to_completed(
        session,
        lines[0].id,
        response={"status_code": 200, "request_id": "ok0", "body": {"id": "chatcmpl-0"}},
    )
    await state.line_to_failed(
        session,
        lines[1].id,
        error={"code": "invalid_request_error", "message": "bad model"},
    )
    await state.line_to_completed(
        session,
        lines[2].id,
        response={"status_code": 200, "request_id": "ok2", "body": {"id": "chatcmpl-2"}},
    )

    await state.batch_to_finalizing(session, batch.id, now=clock.now())
    await finalize_batch(session, batch.id, tmp_storage, now=clock.now())

    fetched = await _refetch(session, Batch, batch.id)
    assert fetched.status == "completed"
    assert fetched.output_file_id is not None
    assert fetched.error_file_id is not None  # there was a failure
    assert fetched.request_counts_total == 3
    assert fetched.request_counts_completed == 2
    assert fetched.request_counts_failed == 1

    out_rows = await _read_jsonl(tmp_storage, fetched.output_file_id, "output")
    assert [r["custom_id"] for r in out_rows] == ["req-0", "req-2"]
    err_rows = await _read_jsonl(tmp_storage, fetched.error_file_id, "error")
    assert [r["custom_id"] for r in err_rows] == ["req-1"]
    assert err_rows[0]["response"] is None
    assert err_rows[0]["error"]["code"] == "invalid_request_error"
    assert err_rows[0]["error"]["message"] == "bad model"


async def test_finalize_all_failed_no_output_file_content(session, engine, tmp_storage) -> None:  # type: ignore[no-untyped-def]
    """All-failed: error_file_id set, output_file_id still set (empty), counts N/0/N.

    OpenAI emits a (possibly empty) output file for every completed batch; the
    error file appears iff any line failed.  With every line failed, the
    output file is empty but still present so ``client.files.content`` on
    ``output_file_id`` succeeds rather than 404ing.
    """
    await tmp_storage.ensure_dirs()
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="in_progress", line_count=2)
    lines = await _claim_all(session, batch.id)
    for ln in lines:
        await state.line_to_failed(
            session, ln.id, error={"code": "server_error", "message": "boom"}
        )

    await state.batch_to_finalizing(session, batch.id, now=clock.now())
    await finalize_batch(session, batch.id, tmp_storage, now=clock.now())

    fetched = await _refetch(session, Batch, batch.id)
    assert fetched.status == "completed"
    assert fetched.output_file_id is not None  # present but empty
    assert fetched.error_file_id is not None
    assert fetched.request_counts_total == 2
    assert fetched.request_counts_completed == 0
    assert fetched.request_counts_failed == 2

    out_rows = await _read_jsonl(tmp_storage, fetched.output_file_id, "output")
    assert out_rows == []
    err_rows = await _read_jsonl(tmp_storage, fetched.error_file_id, "error")
    assert len(err_rows) == 2
    assert [r["custom_id"] for r in err_rows] == ["req-0", "req-1"]


async def test_finalize_files_content_path_points_at_storage_root(
    session, engine, tmp_storage
) -> None:  # type: ignore[no-untyped-def]
    """A FileObject row created by finalize points under the storage root."""
    await tmp_storage.ensure_dirs()
    clock = FakeClock()
    _setup_registries(clock)
    batch = await _make_batch(session, status="in_progress", line_count=1)
    lines = await _claim_all(session, batch.id)
    await state.line_to_completed(
        session,
        lines[0].id,
        response={"status_code": 200, "body": {"id": "x"}},
    )
    await state.batch_to_finalizing(session, batch.id, now=clock.now())
    await finalize_batch(session, batch.id, tmp_storage, now=clock.now())

    fetched = await _refetch(session, Batch, batch.id)
    file_row = await session.get(FileObject, fetched.output_file_id)
    assert file_row is not None
    assert Path(file_row.content_path).is_file()  # actually on disk
    # ``read_bytes`` round-trips the bytes (US-1: client.files.content path).
    chunks = [c async for c in tmp_storage.read_bytes(fetched.output_file_id, "output")]
    assert b"".join(chunks).startswith(b'{"id": "batch_req_')


async def test_finalize_is_idempotent_across_repeated_calls(session, engine, tmp_storage) -> None:  # type: ignore[no-untyped-def]
    """Re-finalizing a ``completed`` batch is a no-op: counts and file ids stable.

    The guarded ``finalizing → completed`` transition updates 0 rows on the
    second call (status is already ``completed``), so counts/file_ids don't
    double up.  A second finalize would create new orphaned file rows on disk,
    but the batch row's references stay pinned to the first finalize's ids —
    the orphan is harmless and not caller-visible.
    """
    await tmp_storage.ensure_dirs()
    clock = FakeClock()
    _setup_registries(clock)
    batch = await _make_batch(session, status="in_progress", line_count=1)
    lines = await _claim_all(session, batch.id)
    await state.line_to_completed(
        session,
        lines[0].id,
        response={"status_code": 200, "body": {"id": "x"}},
    )
    await state.batch_to_finalizing(session, batch.id, now=clock.now())
    await finalize_batch(session, batch.id, tmp_storage, now=clock.now())

    first = await _refetch(session, Batch, batch.id)
    assert first.status == "completed"
    first_output_id = first.output_file_id

    # The batch is no longer ``finalizing`` → ``batch_to_completed`` returns
    # False (0 rows updated), so the second run is a no-op on the batch row.
    await finalize_batch(session, batch.id, tmp_storage, now=clock.now())
    second = await _refetch(session, Batch, batch.id)
    assert second.status == "completed"
    assert second.output_file_id == first_output_id
    assert second.request_counts_total == 1


# ---------------------------------------------------------------------------
# Worker end-to-end: dispatch → finalize → completed
# ---------------------------------------------------------------------------


@respx.mock
async def test_worker_dispatches_then_finalizes(session, engine, tmp_storage) -> None:  # type: ignore[no-untyped-def]
    """End-to-end: 2 completed + 1 failed → batch reaches completed, files populated."""
    await tmp_storage.ensure_dirs()
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="validating", line_count=3)

    respx.post(_UPSTREAM_URL).mock(
        side_effect=[
            _upstream_response(200, headers={"openai-request-id": "req_a"}),
            httpx.Response(400, json={"error": {"code": "bad", "message": "nope"}}),
            _upstream_response(200, headers={"openai-request-id": "req_c"}),
        ]
    )

    worker = _make_worker(engine, clock, tmp_storage)
    await worker.process_batch(batch.id)
    await worker._client.aclose()

    fetched = await _refetch(session, Batch, batch.id)
    assert fetched.status == "completed"
    assert fetched.output_file_id is not None
    assert fetched.error_file_id is not None
    assert fetched.request_counts_total == 3
    assert fetched.request_counts_completed == 2
    assert fetched.request_counts_failed == 1

    out_rows = await _read_jsonl(tmp_storage, fetched.output_file_id, "output")
    assert [r["custom_id"] for r in out_rows] == ["req-0", "req-2"]
    # The request_id header flows through into the output envelope.
    assert out_rows[0]["response"]["request_id"] == "req_a"
    assert out_rows[1]["response"]["request_id"] == "req_c"

    err_rows = await _read_jsonl(tmp_storage, fetched.error_file_id, "error")
    assert [r["custom_id"] for r in err_rows] == ["req-1"]
    assert err_rows[0]["error"]["code"] == "bad"
    assert err_rows[0]["error"]["message"] == "nope"


@respx.mock
async def test_pause_then_resume_then_finalize(session, engine, tmp_storage) -> None:  # type: ignore[no-untyped-def]
    """T12 + T13: 5xx-exhaustion pauses, resume succeeds, finalize reaches completed."""
    await tmp_storage.ensure_dirs()
    clock = FakeClock()
    _setup_registries(clock)

    batch = await _make_batch(session, status="validating", line_count=1)

    respx.post(_UPSTREAM_URL).mock(return_value=httpx.Response(500, json={"error": "srv"}))

    worker = _make_worker(engine, clock, tmp_storage)

    # First pass: all retries exhaust → pause.
    await worker.process_batch(batch.id)
    fetched = await _refetch(session, Batch, batch.id)
    assert fetched.paused_until is not None
    assert fetched.status == "in_progress"

    # Advance past paused_until; second pass succeeds + finalizes.
    clock.advance(61)
    respx.clear()
    respx.post(_UPSTREAM_URL).mock(return_value=_upstream_response(200))
    await worker.process_batch(batch.id)

    fetched = await _refetch(session, Batch, batch.id)
    assert fetched.status == "completed"
    assert fetched.paused_until is None
    assert fetched.output_file_id is not None
    assert fetched.error_file_id is None
    out_rows = await _read_jsonl(tmp_storage, fetched.output_file_id, "output")
    assert len(out_rows) == 1
    assert out_rows[0]["custom_id"] == "req-0"
    assert fetched.request_counts_total == 1
    assert fetched.request_counts_completed == 1
    assert fetched.request_counts_failed == 0

    await worker._client.aclose()
