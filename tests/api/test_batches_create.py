"""T10 — Batches create endpoint (``POST /v1/batches``) — plan T10.

Exercises the create-only flow end-to-end against real Postgres + tmp-dir
storage. The ``app`` fixture mounts both ``/v1/files`` (so tests can upload a
batch input file the realistic way) and ``/v1/batches`` (the route under test);
a hand-built ``ProviderRegistry`` is installed via ``set_registry`` so no
``providers.yaml`` file or env-var secrets are touched.

Coverage per the plan AC:
  - happy path → 200 OpenAI-shaped ``status=validating`` Batch, batch_lines
    persisted with the correct provider/upstream_model split,
  - the official ``openai`` SDK round-trips the response without coercion,
  - fail-at-validation: malformed JSON or missing required fields → batch
    persisted with ``status=failed`` + ``errors.data`` listing offending
    line numbers (1-indexed); no batch_lines rows;
  - bad model prefix (no ``/``, unknown provider, missing ``body.model``) →
    400 ``invalid_request_error`` with ``param=model`` and no batch row;
  - idempotency: same key + same body within TTL → original batch_id, 0 new
    rows; same key + different body → 409; expired key → new batch created;
  - file validation: 404 nonexistent; 400 wrong purpose; 400 status=error;
    400 empty file; 413 over-line-cap on a hand-edited overlong file;
  - schema-enforced boundary: unsupported endpoint / ``completion_window``,
    extra body field → 422;
  - metadata round-trips in the response;
  - all routes require bearer auth.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from pydantic import SecretStr
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from batch_llm_api.api.batches import router as batches_router
from batch_llm_api.api.files import router as files_router
from batch_llm_api.auth import get_authorized_keys
from batch_llm_api.db import get_db_session
from batch_llm_api.errors import BatchAPIError
from batch_llm_api.models import Batch, BatchLine, FileObject, Idempotency
from batch_llm_api.providers import (
    KeyProfile,
    ProviderProfile,
    ProviderRegistry,
    set_registry,
)
from batch_llm_api.storage import Storage, StorageLimits, get_storage

VALID_KEYS: frozenset[str] = frozenset({"dev-key"})
AUTH = {"Authorization": "Bearer dev-key"}


def _make_app() -> FastAPI:
    """Mount files + batches routers (no lifespan; deps overridden per-test)."""
    app = FastAPI()
    # Files is needed so tests can upload a real JSONL input via the API; the
    # route under test is /v1/batches. Order matters only once T15's catch-all
    # proxy lands; both are mounted before any /v1/* so neither shadows.
    app.include_router(files_router)
    app.include_router(batches_router)

    @app.exception_handler(BatchAPIError)
    async def _handle(_request, exc: BatchAPIError):  # type: ignore[no-untyped-def]
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=exc.status_code, content=exc.to_response())

    return app


def _make_registry() -> ProviderRegistry:
    """Two-provider registry with inlined SecretStr values (no env lookups)."""
    return ProviderRegistry(
        {
            "openai": ProviderProfile(
                name="openai",
                base_url="https://api.openai.com/v1",
                keys=[
                    KeyProfile(
                        key_env="OPENAI_API_KEY",
                        rps=10.0,
                        tpm=1_000_000,
                        key=SecretStr("sk-test-AAAA"),
                    )
                ],
            ),
            "mistral": ProviderProfile(
                name="mistral",
                base_url="https://api.mistral.ai/v1",
                keys=[
                    KeyProfile(
                        key_env="MISTRAL_API_KEY",
                        rps=5.0,
                        tpm=500_000,
                        key=SecretStr("sk-test-BBBB"),
                    )
                ],
            ),
        }
    )


# --- fixtures ----------------------------------------------------------------


@pytest_asyncio.fixture
async def maker(engine) -> async_sessionmaker[AsyncSession]:  # type: ignore[no-untyped-def]
    return async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


@pytest_asyncio.fixture
async def _truncate(maker) -> AsyncIterator[None]:  # type: ignore[no-untyped-def]
    """Truncate every table once per test (mirrors tests/api/test_files.py)."""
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
async def storage(tmp_path: Path) -> Storage:
    s = Storage(
        tmp_path / "storage",
        StorageLimits(max_bytes=10 * 1024 * 1024, max_lines=50_000),
    )
    await s.ensure_dirs()
    return s


@pytest_asyncio.fixture
async def app(  # type: ignore[no-untyped-def]
    maker,
    _truncate: None,
    storage: Storage,
) -> AsyncIterator[FastAPI]:
    # Install the provider registry before any route exercises resolution.
    set_registry(_make_registry())
    app = _make_app()

    async def _db() -> AsyncIterator[AsyncSession]:
        async with maker() as s:
            yield s

    app.dependency_overrides[get_db_session] = _db
    app.dependency_overrides[get_authorized_keys] = lambda: VALID_KEYS
    app.dependency_overrides[get_storage] = lambda: storage
    try:
        yield app
    finally:
        # Tear down the registry singleton so other test modules don't observe
        # providers that exist only for these tests.
        from batch_llm_api import providers as prov_mod

        prov_mod._registry = None
        app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# --- helpers ----------------------------------------------------------------


def _line(custom_id: str = "req-0", model: str = "openai/gpt-4o-mini") -> bytes:
    """One JSONL line with trailing newline; ``body.model`` is the only knob."""
    return (
        json.dumps(
            {
                "custom_id": custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {"model": model, "messages": [{"role": "user", "content": "hi"}]},
            }
        )
        + "\n"
    ).encode("utf-8")


def _lines(*specs: tuple[str, str]) -> bytes:
    """Build a JSONL payload from ``((custom_id, model), ...)``; empty if no specs."""
    if not specs:
        return b""
    return b"".join(_line(custom_id=cid, model=m) for cid, m in specs)


async def _upload_file(client: httpx.AsyncClient, body: bytes, filename: str = "in.jsonl") -> str:
    """Upload a JSONL payload via the API and return its ``file_id``."""
    resp = await client.post(
        "/v1/files",
        headers=AUTH,
        files={"file": (filename, body, "application/octet-stream")},
        data={"purpose": "batch"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["id"]


async def _create_batch(
    client: httpx.AsyncClient,
    file_id: str,
    *,
    endpoint: str = "/v1/chat/completions",
    completion_window: str = "24h",
    metadata: dict[str, str] | None = None,
    idempotency_key: str | None = None,
) -> httpx.Response:
    """POST /v1/batches with optional Idempotency-Key header."""
    headers = dict(AUTH)
    if idempotency_key is not None:
        headers["Idempotency-Key"] = idempotency_key
    payload: dict[str, object] = {
        "input_file_id": file_id,
        "endpoint": endpoint,
        "completion_window": completion_window,
    }
    if metadata is not None:
        payload["metadata"] = metadata
    return await client.post("/v1/batches", headers=headers, json=payload)


# --- happy path --------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_returns_validating_batch_with_persisted_lines(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    file_id = await _upload_file(
        client,
        _lines(("req-0", "openai/gpt-4o-mini"), ("req-1", "mistral/mistral-medium")),
    )

    resp = await _create_batch(client, file_id)
    assert resp.status_code == 200, resp.text
    obj = resp.json()

    # OpenAI Batch object shape (spec §4 / schemas.Batch).
    assert obj["object"] == "batch"
    assert obj["id"].startswith("batch_")
    assert obj["endpoint"] == "/v1/chat/completions"
    assert obj["input_file_id"] == file_id
    assert obj["completion_window"] == "24h"
    assert obj["status"] == "validating"
    assert obj["output_file_id"] is None
    assert obj["error_file_id"] is None
    assert obj["errors"] is None
    assert obj["metadata"] is None
    assert obj["request_counts"] == {"total": 0, "completed": 0, "failed": 0}
    # Create-time timestamps populated; in_progress/finalizing/etc are None.
    assert obj["created_at"] is not None
    assert obj["expires_at"] is not None
    assert obj["expires_at"] > obj["created_at"]
    assert obj["in_progress_at"] is None
    assert obj["finalizing_at"] is None
    assert obj["completed_at"] is None

    # BatchLines persisted in order with the provider/model split resolved.
    lines = (
        (
            await db_session.execute(
                select(BatchLine).where(BatchLine.batch_id == obj["id"]).order_by(BatchLine.line_no)
            )
        )
        .scalars()
        .all()
    )
    assert len(lines) == 2
    assert lines[0].custom_id == "req-0"
    assert lines[0].provider == "openai"
    assert lines[0].upstream_model == "gpt-4o-mini"
    assert lines[0].status == "pending"
    assert lines[1].custom_id == "req-1"
    assert lines[1].provider == "mistral"
    assert lines[1].upstream_model == "mistral-medium"

    # Batch row persisted; no idempotency key on this batch.
    batch = await db_session.get(Batch, obj["id"])
    assert batch is not None
    assert batch.status == "validating"
    assert batch.idempotency_key is None


@pytest.mark.asyncio
async def test_create_response_round_trips_with_openai_sdk(
    client: httpx.AsyncClient,
) -> None:
    """Drop-in SDK must parse the create response without coercion (US-1 proof)."""
    from openai.types.batch import Batch as SdkBatch

    file_id = await _upload_file(client, _lines(("req-0", "openai/gpt-4o-mini")))
    resp = await _create_batch(client, file_id)
    assert resp.status_code == 200, resp.text
    parsed = SdkBatch.model_validate(resp.json())
    assert parsed.id.startswith("batch_")
    assert parsed.status == "validating"
    assert parsed.endpoint == "/v1/chat/completions"
    assert parsed.completion_window == "24h"


@pytest.mark.asyncio
async def test_create_metadata_round_trips(client: httpx.AsyncClient) -> None:
    file_id = await _upload_file(client, _lines(("req-0", "openai/gpt-4o-mini")))
    resp = await _create_batch(client, file_id, metadata={"description": "nightly eval job"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["metadata"] == {"description": "nightly eval job"}


# --- fail-at-validation: malformed JSON / missing required fields -------------


@pytest.mark.asyncio
async def test_create_with_malformed_json_line_fails_validation(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    # Line 1 valid, line 2 malformed JSON, line 3 valid.
    payload = _line("req-0") + b"{not valid json}\n" + _line("req-2")
    file_id = await _upload_file(client, payload)

    resp = await _create_batch(client, file_id)
    assert resp.status_code == 200, resp.text
    obj = resp.json()
    assert obj["status"] == "failed"
    assert obj["failed_at"] is not None
    assert obj["errors"] is not None
    err_data = obj["errors"]["data"]
    assert len(err_data) == 1
    assert err_data[0]["line"] == 2
    assert err_data[0]["code"] == "invalid_request"
    assert "Line 2" in err_data[0]["message"]

    # No batch_lines persisted; the batch row exists in failed.
    line_rows = (
        (await db_session.execute(select(BatchLine).where(BatchLine.batch_id == obj["id"])))
        .scalars()
        .all()
    )
    assert line_rows == []
    batch = await db_session.get(Batch, obj["id"])
    assert batch is not None
    assert batch.status == "failed"


@pytest.mark.asyncio
async def test_create_with_missing_required_field_fails_validation(
    client: httpx.AsyncClient,
) -> None:
    # Missing ``body`` field on line 1; line 2 valid.
    missing_body = (
        json.dumps({"custom_id": "req-0", "method": "POST", "url": "/v1/chat/completions"}) + "\n"
    ).encode("utf-8")
    payload = missing_body + _line("req-1")
    file_id = await _upload_file(client, payload)

    resp = await _create_batch(client, file_id)
    assert resp.status_code == 200, resp.text
    obj = resp.json()
    assert obj["status"] == "failed"
    assert len(obj["errors"]["data"]) == 1
    assert obj["errors"]["data"][0]["line"] == 1


@pytest.mark.asyncio
async def test_create_collects_all_bad_lines_in_errors_data(
    client: httpx.AsyncClient,
) -> None:
    # Lines 1 and 3 malformed; line 2 valid.
    payload = b"not json\n" + _line("req-1") + b"{also bad}\n"
    file_id = await _upload_file(client, payload)

    resp = await _create_batch(client, file_id)
    assert resp.status_code == 200, resp.text
    obj = resp.json()
    assert obj["status"] == "failed"
    assert [e["line"] for e in obj["errors"]["data"]] == [1, 3]


@pytest.mark.asyncio
async def test_failed_validation_batch_is_idempotent(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """Retrying with the same key + same body returns the same failed batch."""
    payload = b"not json\n"
    file_id = await _upload_file(client, payload)

    r1 = await _create_batch(client, file_id, idempotency_key="abc")
    assert r1.status_code == 200, r1.text
    assert r1.json()["status"] == "failed"

    r2 = await _create_batch(client, file_id, idempotency_key="abc")
    assert r2.status_code == 200, r2.text
    assert r2.json()["id"] == r1.json()["id"]

    # Only one batch row, one idempotency row.
    batches = (await db_session.execute(select(Batch))).scalars().all()
    assert len(batches) == 1
    idems = (await db_session.execute(select(Idempotency))).scalars().all()
    assert len(idems) == 1


# --- bad-model-prefix 400 (no batch row persisted) ---------------------------


@pytest.mark.asyncio
async def test_create_missing_slash_prefix_is_400_no_batch_row(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    file_id = await _upload_file(client, _lines(("req-0", "gpt-4o-mini")))
    resp = await _create_batch(client, file_id)
    assert resp.status_code == 400
    err = resp.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert err["param"] == "model"
    assert err["code"] == "invalid_model"

    # No batch row, no batch_lines persisted.
    assert (await db_session.execute(select(Batch))).scalars().all() == []
    assert (await db_session.execute(select(BatchLine))).scalars().all() == []


@pytest.mark.asyncio
async def test_create_unknown_provider_is_400_param_model(
    client: httpx.AsyncClient,
) -> None:
    file_id = await _upload_file(client, _lines(("req-0", "unknownprov/foo")))
    resp = await _create_batch(client, file_id)
    assert resp.status_code == 400
    assert resp.json()["error"]["param"] == "model"
    assert resp.json()["error"]["code"] == "invalid_model"


@pytest.mark.asyncio
async def test_create_empty_upstream_after_slash_is_400(
    client: httpx.AsyncClient,
) -> None:
    file_id = await _upload_file(client, _lines(("req-0", "openai/")))
    resp = await _create_batch(client, file_id)
    assert resp.status_code == 400
    assert resp.json()["error"]["param"] == "model"


@pytest.mark.asyncio
async def test_create_missing_body_model_field_is_400(
    client: httpx.AsyncClient,
) -> None:
    # body present but no ``model`` key.
    line = (
        json.dumps(
            {
                "custom_id": "req-0",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {"messages": []},
            }
        )
        + "\n"
    ).encode("utf-8")
    file_id = await _upload_file(client, line)
    resp = await _create_batch(client, file_id)
    assert resp.status_code == 400
    assert resp.json()["error"]["param"] == "model"


# --- idempotency: dedup, mismatch, expired -----------------------------------


@pytest.mark.asyncio
async def test_idempotency_same_key_same_body_returns_original_batch(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    file_id = await _upload_file(client, _lines(("req-0", "openai/gpt-4o-mini")))
    r1 = await _create_batch(client, file_id, idempotency_key="abc")
    assert r1.status_code == 200
    batch_id_1 = r1.json()["id"]

    r2 = await _create_batch(client, file_id, idempotency_key="abc")
    assert r2.status_code == 200
    assert r2.json()["id"] == batch_id_1

    # No new rows.
    batches = (await db_session.execute(select(Batch))).scalars().all()
    assert len(batches) == 1
    idems = (await db_session.execute(select(Idempotency))).scalars().all()
    assert len(idems) == 1
    assert idems[0].key == "abc"
    assert idems[0].batch_id == batch_id_1


@pytest.mark.asyncio
async def test_idempotency_same_key_different_body_returns_409(
    client: httpx.AsyncClient,
) -> None:
    file_id = await _upload_file(client, _lines(("req-0", "openai/gpt-4o-mini")))
    r1 = await _create_batch(client, file_id, idempotency_key="abc")
    assert r1.status_code == 200

    # Different body: switch endpoints so the canonical hash differs.
    r2 = await _create_batch(client, file_id, endpoint="/v1/embeddings", idempotency_key="abc")
    assert r2.status_code == 409
    err = r2.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert err["code"] == "idempotency_key_conflict"
    assert err["param"] == "idempotency_key"


@pytest.mark.asyncio
async def test_idempotency_expired_key_creates_new_batch(
    client: httpx.AsyncClient, maker: async_sessionmaker[AsyncSession]
) -> None:
    """An expired idempotency row is treated as not-present."""
    file_id = await _upload_file(client, _lines(("req-0", "openai/gpt-4o-mini")))

    # First request creates the original batch + idempotency row.
    r1 = await _create_batch(client, file_id, idempotency_key="abc")
    assert r1.status_code == 200
    original_id = r1.json()["id"]

    # Forcefully expire the idempotency row by back-dating expires_at past now.
    async with maker() as s:
        original_idem = await s.get(Idempotency, "abc")
        assert original_idem is not None
        original_idem.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        await s.commit()

    # Retry with same key + same body — should succeed, creating a NEW batch
    # (the expired prior record is cleaned out by _lookup_idempotency).
    r2 = await _create_batch(client, file_id, idempotency_key="abc")
    assert r2.status_code == 200
    assert r2.json()["id"] != original_id

    # Two batches, one idempotency row pointing at the newest batch. The
    # route deleted+re-inserted the same PK ("abc") in its own session; we
    # open a fresh session to bypass our identity-map cache so we observe the
    # committed new row rather than a stale in-memory object.
    async with maker() as s:
        batches = list(
            (await s.execute(select(Batch).execution_options(populate_existing=True)))
            .scalars()
            .all()
        )
        assert len(batches) == 2
        idems = list(
            (await s.execute(select(Idempotency).execution_options(populate_existing=True)))
            .scalars()
            .all()
        )
        assert len(idems) == 1
        assert idems[0].batch_id == r2.json()["id"]


@pytest.mark.asyncio
async def test_idempotency_no_key_creates_independent_batches(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    file_id = await _upload_file(client, _lines(("req-0", "openai/gpt-4o-mini")))

    r1 = await _create_batch(client, file_id)
    r2 = await _create_batch(client, file_id)
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json()["id"] != r2.json()["id"]

    # No idempotency rows at all.
    assert (await db_session.execute(select(Idempotency))).scalars().all() == []


# --- idempotency: concurrent same-key creates (first-writer-wins) ------------


@pytest.mark.asyncio
async def test_idempotency_concurrent_same_key_same_body_one_batch(
    client: httpx.AsyncClient, maker: async_sessionmaker[AsyncSession]
) -> None:
    """Two truly concurrent creates with the same key + body: one batch, no 500.

    Without the ON CONFLICT claim, both requests pass the initial lookup, both
    insert the idempotency row, and one dies on the unique constraint at commit
    time (spec US-3: same key + same body → same batch, never an error).
    """
    file_id = await _upload_file(client, _lines(("req-0", "openai/gpt-4o-mini")))

    r1, r2 = await asyncio.gather(
        _create_batch(client, file_id, idempotency_key="race"),
        _create_batch(client, file_id, idempotency_key="race"),
    )

    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["id"] == r2.json()["id"]

    async with maker() as s:
        batches = list(
            (await s.execute(select(Batch).execution_options(populate_existing=True)))
            .scalars()
            .all()
        )
        assert len(batches) == 1
        idems = list(
            (await s.execute(select(Idempotency).execution_options(populate_existing=True)))
            .scalars()
            .all()
        )
        assert len(idems) == 1
        # The loser's half-built batch_lines were rolled back, not duplicated.
        lines = list(
            (await s.execute(select(BatchLine).execution_options(populate_existing=True)))
            .scalars()
            .all()
        )
        assert len(lines) == 1


@pytest.mark.asyncio
async def test_idempotency_concurrent_same_key_different_body_one_409(
    client: httpx.AsyncClient,
) -> None:
    """A same-key race with different bodies: exactly one 200 and one 409."""
    file_id = await _upload_file(client, _lines(("req-0", "openai/gpt-4o-mini")))

    r1, r2 = await asyncio.gather(
        _create_batch(client, file_id, idempotency_key="race"),
        _create_batch(client, file_id, endpoint="/v1/embeddings", idempotency_key="race"),
    )

    assert sorted(r.status_code for r in (r1, r2)) == [200, 409]


@pytest.mark.asyncio
async def test_idempotency_claim_loser_blocks_and_resolves_winner(
    maker: async_sessionmaker[AsyncSession],
    _truncate: None,
) -> None:
    """First-writer-wins under a genuinely overlapping unique-index conflict.

    The losing claim INSERT waits on the winner's uncommitted index entry and
    reports no inserted row once the winner commits; the loser then rolls back
    its own batch and resolves the winner's batch — never a 500.
    """
    from batch_llm_api.api.batches import _commit_with_idempotency_claim

    now = datetime.now(tz=UTC)

    async def winner() -> Batch:
        async with maker() as s:
            batch = Batch(
                endpoint="/v1/chat/completions",
                input_file_id="file_x",
                status="validating",
            )
            s.add(batch)
            await s.flush()
            await asyncio.sleep(0.3)  # hold the uncommitted unique entry
            return await _commit_with_idempotency_claim(
                s,
                batch_row=batch,
                idempotency_key="race",
                body_hash="h" * 64,
                now=now,
            )

    async def loser() -> Batch:
        await asyncio.sleep(0.05)  # start after the winner holds the entry
        async with maker() as s:
            batch = Batch(
                endpoint="/v1/chat/completions",
                input_file_id="file_x",
                status="validating",
            )
            s.add(batch)
            await s.flush()
            return await _commit_with_idempotency_claim(
                s,
                batch_row=batch,
                idempotency_key="race",
                body_hash="h" * 64,
                now=now,
            )

    won, lost = await asyncio.gather(winner(), loser())
    assert lost.id == won.id

    async with maker() as s:
        assert len(list((await s.execute(select(Batch))).scalars().all())) == 1
        assert len(list((await s.execute(select(Idempotency))).scalars().all())) == 1


@pytest.mark.asyncio
async def test_idempotency_claim_hash_mismatch_loser_gets_409(
    maker: async_sessionmaker[AsyncSession],
    _truncate: None,
) -> None:
    """The ON CONFLICT fallback enforces the body-hash rule.

    Sequential here (no clock games): the loser skips the initial lookup
    short-circuit and exercises the claim path directly — differing bodies
    still surface the 409 envelope, and the loser's batch is rolled back.
    """
    from batch_llm_api.api.batches import _commit_with_idempotency_claim
    from batch_llm_api.errors import ConflictError

    now = datetime.now(tz=UTC)

    async with maker() as s:
        batch = Batch(
            endpoint="/v1/chat/completions",
            input_file_id="file_x",
            status="validating",
        )
        s.add(batch)
        await s.flush()
        await _commit_with_idempotency_claim(
            s,
            batch_row=batch,
            idempotency_key="race",
            body_hash="h" * 64,
            now=now,
        )

    async with maker() as s:
        batch = Batch(
            endpoint="/v1/chat/completions",
            input_file_id="file_x",
            status="validating",
        )
        s.add(batch)
        await s.flush()
        with pytest.raises(ConflictError, match="different request body"):
            await _commit_with_idempotency_claim(
                s,
                batch_row=batch,
                idempotency_key="race",
                body_hash="g" * 64,
                now=now,
            )

    # The loser's batch rolled back with the conflict.
    async with maker() as s:
        assert len(list((await s.execute(select(Batch))).scalars().all())) == 1


# --- file lookup / boundary validation --------------------------------------


@pytest.mark.asyncio
async def test_create_nonexistent_input_file_returns_404(
    client: httpx.AsyncClient,
) -> None:
    resp = await _create_batch(client, "file_does_not_exist")
    assert resp.status_code == 404
    err = resp.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert err["code"] == "not_found"
    assert err["param"] == "input_file_id"


@pytest.mark.asyncio
async def test_create_wrong_purpose_file_returns_400(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    # Plant a file with purpose=batch_output directly.
    row = FileObject(
        id="file_out",
        bytes=10,
        filename="out.jsonl",
        purpose="batch_output",
        status="processed",
        content_path="/tmp/out.jsonl",
    )
    db_session.add(row)
    await db_session.commit()

    resp = await _create_batch(client, "file_out")
    assert resp.status_code == 400
    err = resp.json()["error"]
    assert err["param"] == "input_file_id"
    assert err["code"] == "invalid_purpose"


@pytest.mark.asyncio
async def test_create_error_status_file_returns_400(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    row = FileObject(
        id="file_err",
        bytes=10,
        filename="err.jsonl",
        purpose="batch",
        status="error",
        content_path="/tmp/err.jsonl",
    )
    db_session.add(row)
    await db_session.commit()

    resp = await _create_batch(client, "file_err")
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "file_error"


@pytest.mark.asyncio
async def test_create_accepts_uploaded_status_file(
    client: httpx.AsyncClient,
) -> None:
    """A freshly-uploaded file has status=uploaded; the create route accepts it
    because uploads are atomic in v1 (T6 ``os.replace``) — there is no
    async-pending "processing" step to wait out (spec §3 "is processed")."""
    file_id = await _upload_file(client, _lines(("req-0", "openai/gpt-4o-mini")))
    resp = await _create_batch(client, file_id)
    assert resp.status_code == 200, resp.text


@pytest.mark.asyncio
async def test_create_empty_input_file_returns_400(
    client: httpx.AsyncClient,
) -> None:
    """An empty file (zero lines) is rejected at create time even though T6
    persists it as a zero-byte artefact."""
    file_id = await _upload_file(client, b"")
    r = await _create_batch(client, file_id)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "empty_file"


@pytest.mark.asyncio
async def test_create_overlong_input_returns_413(
    app: FastAPI,
    db_session: AsyncSession,
    storage: Storage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-enforce MAX_LINES_PER_BATCH at create time when an overlong file is
    already on disk (paranoid against hand-edited rows / config bumps; T6
    already enforces the cap at upload time)."""
    import aiofiles

    from batch_llm_api.config import settings as cfg

    # Tighten the configured limit for the duration of this test only.
    monkeypatch.setattr(cfg, "max_lines_per_batch", 50)

    file_id = "file_overlong_hand"
    overlong = b"".join(_line(f"req-{i}") for i in range(51))

    # Plant the JSONL on disk at the storage's expected input path; the dirs
    # already exist (``storage`` fixture called ensure_dirs).
    async with aiofiles.open(storage.final_path(file_id, "input"), "wb") as f:
        await f.write(overlong)

    # Plant a FileObject row so the create route can resolve ``input_file_id``.
    db_session.add(
        FileObject(
            id=file_id,
            bytes=len(overlong),
            filename="overlong.jsonl",
            purpose="batch",
            status="uploaded",
            content_path=str(storage.final_path(file_id, "input")),
        )
    )
    await db_session.commit()

    # New client against the same app (the storage / db overrides are intact).
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        r = await _create_batch(c, file_id)
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "file_too_large"


# --- schema-enforced boundary validation ------------------------------------


@pytest.mark.asyncio
async def test_create_unsupported_endpoint_returns_422(
    client: httpx.AsyncClient,
) -> None:
    file_id = await _upload_file(client, _lines(("req-0", "openai/gpt-4o-mini")))
    resp = await _create_batch(client, file_id, endpoint="/v1/responses")
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_create_unsupported_completion_window_returns_422(
    client: httpx.AsyncClient,
) -> None:
    file_id = await _upload_file(client, _lines(("req-0", "openai/gpt-4o-mini")))
    resp = await _create_batch(client, file_id, completion_window="12h")
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_create_extra_body_field_rejected(client: httpx.AsyncClient) -> None:
    """``BatchCreate`` is ``extra="forbid"`` so unknown fields surface 422."""
    file_id = await _upload_file(client, _lines(("req-0", "openai/gpt-4o-mini")))
    resp = await client.post(
        "/v1/batches",
        headers=AUTH,
        json={
            "input_file_id": file_id,
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "output_expires_after": {"anchor": "created_at"},
        },
    )
    assert resp.status_code == 422


# --- auth guard --------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_requires_bearer(client: httpx.AsyncClient) -> None:
    """All /v1/batches routes require bearer auth (spec §5)."""
    resp = await client.post(
        "/v1/batches",
        json={
            "input_file_id": "file_x",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
        },
    )
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] in ("missing_authorization", "invalid_api_key")
