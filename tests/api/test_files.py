"""Files API (`/v1/files`) end-to-end via httpx ASGI transport — plan T7.

Exercises the OpenAI-shaped /v1/files endpoints against a real Postgres test DB
and a tmp-dir ``Storage`` instance. All FastAPI dependencies are overridden in
the test app so no ``.env`` / lifespan / providers.yaml is touched; the routes
under test are exactly the router in ``batch_llm_api.api.files`` mounted on a
fresh FastAPI with the OpenAI-shaped exception handler wired (mirrors main.py).

Coverage spans the plan ACs:
  - upload round-trips bytes through a streaming multipart body,
  - oversize/overline uploads surface as 413 OpenAI envelopes,
  - ``fine-tune`` purpose is rejected as 400 ``param=purpose``,
  - list paginates by cursor (``after``/``limit``/``order``/``purpose``),
  - retrieve + content return the persisted shape and original bytes,
  - delete happy path removes the row and the on-disk artefact,
  - delete is refused (409 ``file_in_use``) while a referencing batch is
    non-terminal; permitted once the referencing batch reaches a terminal state,
  - the official ``openai`` SDK round-trips the upload + retrieve responses.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from batch_llm_api.api.files import router as files_router
from batch_llm_api.auth import get_authorized_keys
from batch_llm_api.db import get_db_session
from batch_llm_api.errors import BatchAPIError
from batch_llm_api.models import Batch, FileObject
from batch_llm_api.storage import Storage, StorageLimits, get_storage

# Re-exported so future tests can mirror the pattern; harmless if unused.
__all__ = ["TestClient"]


VALID_KEYS: frozenset[str] = frozenset({"dev-key"})


def _make_app() -> FastAPI:
    app = FastAPI()
    app.include_router(files_router)

    @app.exception_handler(BatchAPIError)
    async def _handle(_request, exc: BatchAPIError):  # type: ignore[no-untyped-def]
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=exc.status_code, content=exc.to_response())

    return app


# --- fixtures ----------------------------------------------------------------


@pytest_asyncio.fixture
async def maker(engine) -> async_sessionmaker[AsyncSession]:  # type: ignore[no-untyped-def]
    return async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


@pytest_asyncio.fixture
async def db_session(maker, _truncate: None) -> AsyncIterator[AsyncSession]:  # type: ignore[no-untyped-def]
    """Per-test DB session bound to the same engine; truncate is delegated to ``_truncate``."""
    async with maker() as s:
        yield s


@pytest_asyncio.fixture
async def _truncate(maker) -> AsyncIterator[None]:  # type: ignore[no-untyped-def]
    """Truncate every table once per test so each list/upload starts clean.

    The truncate is in its own fixture (not folded into ``db_session``) so tests
    that only pull in ``client``/``app`` (and never request ``db_session``)
    still pay the truncate cost before any request runs. Tests that need a DB
    handle for assertions depend on ``db_session`` which itself depends on this.
    """
    async with maker() as s:
        await s.execute(
            text("TRUNCATE batch_lines, batches, files, idempotency RESTART IDENTITY CASCADE")
        )
        await s.commit()
    yield


@pytest_asyncio.fixture
async def storage(tmp_path: Path) -> Storage:
    s = Storage(
        tmp_path / "storage",
        StorageLimits(max_bytes=10 * 1024 * 1024, max_lines=50_000),
    )
    await s.ensure_dirs()
    return s


@pytest_asyncio.fixture
async def app(maker, _truncate: None, storage: Storage) -> AsyncIterator[FastAPI]:  # type: ignore[no-untyped-def]
    app = _make_app()

    async def _db() -> AsyncIterator[AsyncSession]:
        async with maker() as s:
            yield s

    app.dependency_overrides[get_db_session] = _db
    app.dependency_overrides[get_authorized_keys] = lambda: VALID_KEYS
    app.dependency_overrides[get_storage] = lambda: storage
    yield app
    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


AUTH = {"Authorization": "Bearer dev-key"}


def _lines(n: int) -> bytes:
    out = bytearray()
    for i in range(n):
        out.extend(
            b'{"custom_id":"req-'
            + str(i).encode()
            + b'","method":"POST","url":"/v1/chat/completions","body":{}}\n'
        )
    return bytes(out)


# --- upload round-trip -------------------------------------------------------


@pytest.mark.asyncio
async def test_upload_batch_round_trips_bytes_and_shape(client: httpx.AsyncClient) -> None:
    body = _lines(3)
    # httpx multipart: pass files=[("file", (filename, content, mime))].
    resp = await client.post(
        "/v1/files",
        headers=AUTH,
        files={"file": ("in.jsonl", body, "application/octet-stream")},
        data={"purpose": "batch"},
    )
    assert resp.status_code == 200, resp.text
    obj = resp.json()
    assert obj["object"] == "file"
    assert obj["purpose"] == "batch"
    assert obj["status"] == "uploaded"
    assert obj["bytes"] == len(body)
    assert obj["filename"] == "in.jsonl"
    # v1 never populates expires_at; SDK round-trips absent optionals, so the
    # wire emits ``null`` rather than omitting the key.
    assert obj["expires_at"] is None
    assert obj["id"].startswith("file_")

    # Retrieve returns the same shape.
    got = await client.get(f"/v1/files/{obj['id']}", headers=AUTH)
    assert got.status_code == 200
    assert got.json() == obj

    # Content returns the original bytes verbatim.
    raw = await client.get(f"/v1/files/{obj['id']}/content", headers=AUTH)
    assert raw.status_code == 200
    assert raw.content == body
    assert raw.headers["content-type"] == "application/binary"
    assert "in.jsonl" in raw.headers["content-disposition"]


@pytest.mark.asyncio
async def test_upload_round_trips_with_openai_sdk(client: httpx.AsyncClient) -> None:
    """Drop-in SDK must parse upload + retrieve responses without coercion."""
    from openai.types.file_object import FileObject as SdkFileObject

    body = _lines(1)
    resp = await client.post(
        "/v1/files",
        headers=AUTH,
        files={"file": ("in.jsonl", body, "application/octet-stream")},
        data={"purpose": "batch"},
    )
    obj = resp.json()
    parsed = SdkFileObject.model_validate(obj)
    assert parsed.id == obj["id"]
    assert parsed.purpose == "batch"
    assert parsed.bytes == len(body)


# --- invalid purpose (400) ---------------------------------------------------


@pytest.mark.asyncio
async def test_upload_fine_tune_purpose_rejected(client: httpx.AsyncClient) -> None:
    resp = await client.post(
        "/v1/files",
        headers=AUTH,
        files={"file": ("a.jsonl", _lines(1), "application/octet-stream")},
        data={"purpose": "fine-tune"},
    )
    assert resp.status_code == 400
    err = resp.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert err["param"] == "purpose"
    assert err["code"] == "invalid_purpose"


@pytest.mark.asyncio
async def test_upload_unknown_purpose_rejected(client: httpx.AsyncClient) -> None:
    resp = await client.post(
        "/v1/files",
        headers=AUTH,
        files={"file": ("a.jsonl", _lines(1), "application/octet-stream")},
        data={"purpose": "vision"},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["param"] == "purpose"


@pytest.mark.asyncio
async def test_upload_missing_file_part_rejected(client: httpx.AsyncClient) -> None:
    resp = await client.post(
        "/v1/files",
        headers=AUTH,
        # No files= key at all — FastAPI returns 422, but a missing-file part
        # within multipart (empty filename) is our 400 path which is exercised
        # separately. Here, assert the route is unreachable without the part.
        data={"purpose": "batch"},
    )
    # FastAPI raises a 422 for a missing required Form/File part — that's the
    # boundary layer, not our BadRequestError, so we accept 422.
    assert resp.status_code in (400, 422)


# --- 413 size + line caps ---------------------------------------------------


@pytest.mark.asyncio
async def test_oversize_upload_returns_413_envelope(app: FastAPI, tmp_path: Path) -> None:
    """Override storage to a tiny byte cap so the streaming guard trips."""
    tiny = Storage(
        tmp_path / "tiny",
        StorageLimits(max_bytes=32, max_lines=50_000),
    )
    await tiny.ensure_dirs()
    app.dependency_overrides[get_storage] = lambda: tiny

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        big = b"x" * 128
        resp = await c.post(
            "/v1/files",
            headers=AUTH,
            files={"file": ("big.jsonl", big, "application/octet-stream")},
            data={"purpose": "batch"},
        )
    assert resp.status_code == 413
    err = resp.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert err["code"] == "file_too_large"


@pytest.mark.asyncio
async def test_overlong_upload_returns_413_envelope(app: FastAPI, tmp_path: Path) -> None:
    tiny = Storage(
        tmp_path / "tiny2",
        StorageLimits(max_bytes=10 * 1024 * 1024, max_lines=2),
    )
    await tiny.ensure_dirs()
    app.dependency_overrides[get_storage] = lambda: tiny

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        body = _lines(3)  # 3 lines vs 2-line cap
        resp = await c.post(
            "/v1/files",
            headers=AUTH,
            files={"file": ("many.jsonl", body, "application/octet-stream")},
            data={"purpose": "batch"},
        )
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "file_too_large"


# --- list + pagination ------------------------------------------------------


@pytest.mark.asyncio
async def test_list_empty_returns_list_envelope(client: httpx.AsyncClient) -> None:
    resp = await client.get("/v1/files", headers=AUTH)
    assert resp.status_code == 200
    obj = resp.json()
    assert obj["object"] == "list"
    assert obj["data"] == []
    assert obj["has_more"] is False
    assert obj["first_id"] is None
    assert obj["last_id"] is None


@pytest.mark.asyncio
async def test_list_returns_all_uploaded_in_desc_order(client: httpx.AsyncClient) -> None:
    ids: list[str] = []
    for i in range(3):
        resp = await client.post(
            "/v1/files",
            headers=AUTH,
            files={"file": (f"f{i}.jsonl", _lines(1), "application/octet-stream")},
            data={"purpose": "batch"},
        )
        assert resp.status_code == 200
        ids.append(resp.json()["id"])

    resp = await client.get("/v1/files", headers=AUTH)
    assert resp.status_code == 200
    obj = resp.json()
    assert [f["id"] for f in obj["data"]] == list(reversed(ids))
    assert obj["first_id"] == ids[-1]
    assert obj["last_id"] == ids[0]
    assert obj["has_more"] is False


@pytest.mark.asyncio
async def test_list_after_cursor_paginates(client: httpx.AsyncClient) -> None:
    ids: list[str] = []
    for i in range(5):
        resp = await client.post(
            "/v1/files",
            headers=AUTH,
            files={"file": (f"f{i}.jsonl", _lines(1), "application/octet-stream")},
            data={"purpose": "batch"},
        )
        ids.append(resp.json()["id"])

    # desc order: [ids[4], ids[3], ids[2], ids[1], ids[0]]
    # ask for limit=2 → first page = [ids[4], ids[3]] with has_more
    page = await client.get("/v1/files?limit=2", headers=AUTH)
    obj = page.json()
    assert [f["id"] for f in obj["data"]] == [ids[4], ids[3]]
    assert obj["has_more"] is True
    assert obj["last_id"] == ids[3]

    # after=ids[3] → next page = [ids[2], ids[1]] with has_more
    page2 = await client.get(f"/v1/files?limit=2&after={ids[3]}", headers=AUTH)
    obj2 = page2.json()
    assert [f["id"] for f in obj2["data"]] == [ids[2], ids[1]]
    assert obj2["has_more"] is True

    # after=ids[1] → final page = [ids[0]] with has_more=False
    page3 = await client.get(f"/v1/files?limit=2&after={ids[1]}", headers=AUTH)
    obj3 = page3.json()
    assert [f["id"] for f in obj3["data"]] == [ids[0]]
    assert obj3["has_more"] is False


@pytest.mark.asyncio
async def test_list_asc_order(client: httpx.AsyncClient) -> None:
    ids: list[str] = []
    for i in range(3):
        resp = await client.post(
            "/v1/files",
            headers=AUTH,
            files={"file": (f"f{i}.jsonl", _lines(1), "application/octet-stream")},
            data={"purpose": "batch"},
        )
        ids.append(resp.json()["id"])

    resp = await client.get("/v1/files?order=asc", headers=AUTH)
    assert [f["id"] for f in resp.json()["data"]] == ids


@pytest.mark.asyncio
async def test_list_purpose_filter_batches_batch_output_with_batch_error(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    # Upload two batch-purpose files the normal way.
    for i in range(2):
        await client.post(
            "/v1/files",
            headers=AUTH,
            files={"file": (f"b{i}.jsonl", _lines(1), "application/octet-stream")},
            data={"purpose": "batch"},
        )

    # Insert a batch_error row directly so we exercise the wire-folding
    # + purpose=no-match path; ``batch_error`` is what the dispatcher writes
    # in T13, not what the upload route accepts.
    err_row = FileObject(
        bytes=10,
        filename="err.jsonl",
        purpose="batch_error",
        status="processed",
        content_path="/tmp/err.jsonl",
    )
    db_session.add(err_row)
    out_row = FileObject(
        bytes=10,
        filename="out.jsonl",
        purpose="batch_output",
        status="processed",
        content_path="/tmp/out.jsonl",
    )
    db_session.add(out_row)
    await db_session.commit()

    # purpose=batch → only the two uploads
    resp = await client.get("/v1/files?purpose=batch", headers=AUTH)
    obj = resp.json()
    assert len(obj["data"]) == 2
    assert all(f["purpose"] == "batch" for f in obj["data"])

    # purpose=batch_output folds in batch_error rows too (wire emits batch_output for both)
    resp2 = await client.get("/v1/files?purpose=batch_output", headers=AUTH)
    obj2 = resp2.json()
    # both stored batch_output and batch_error rows surface; wire purpose is batch_output
    purposes = {f["purpose"] for f in obj2["data"]}
    assert purposes == {"batch_output"}
    assert len(obj2["data"]) == 2


# --- retrieve / content 404s ------------------------------------------------


@pytest.mark.asyncio
async def test_retrieve_missing_returns_404(client: httpx.AsyncClient) -> None:
    resp = await client.get("/v1/files/file_nope", headers=AUTH)
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_found"


@pytest.mark.asyncio
async def test_content_missing_returns_404(client: httpx.AsyncClient) -> None:
    resp = await client.get("/v1/files/file_nope/content", headers=AUTH)
    assert resp.status_code == 404
    assert resp.json()["error"]["type"] == "invalid_request_error"


# --- delete happy path + refusal -------------------------------------------


@pytest.mark.asyncio
async def test_delete_removes_row_and_disk_artefact(
    client: httpx.AsyncClient, storage: Storage, db_session: AsyncSession
) -> None:
    body = _lines(1)
    up = await client.post(
        "/v1/files",
        headers=AUTH,
        files={"file": ("in.jsonl", body, "application/octet-stream")},
        data={"purpose": "batch"},
    )
    file_id = up.json()["id"]
    assert (storage.final_path(file_id, "input")).exists()

    dele = await client.delete(f"/v1/files/{file_id}", headers=AUTH)
    assert dele.status_code == 200
    obj = dele.json()
    assert obj == {"id": file_id, "object": "file", "deleted": True}

    # Row gone from DB.
    fetched = await db_session.get(FileObject, file_id)
    assert fetched is None
    # FS artifact gone too.
    assert not storage.final_path(file_id, "input").exists()
    assert not storage.tmp_path(file_id, "input").exists()

    # Subsequent retrieve 404s.
    got = await client.get(f"/v1/files/{file_id}", headers=AUTH)
    assert got.status_code == 404


@pytest.mark.asyncio
async def test_delete_missing_returns_404(client: httpx.AsyncClient) -> None:
    resp = await client.delete("/v1/files/file_nope", headers=AUTH)
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_delete_refused_while_batch_non_terminal(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """Delete is refused (409 file_in_use) while a referencing batch is in_progress."""
    body = _lines(2)
    up = await client.post(
        "/v1/files",
        headers=AUTH,
        files={"file": ("in.jsonl", body, "application/octet-stream")},
        data={"purpose": "batch"},
    )
    file_id = up.json()["id"]

    batch = Batch(
        endpoint="/v1/chat/completions",
        input_file_id=file_id,
        status="in_progress",
    )
    db_session.add(batch)
    await db_session.commit()

    dele = await client.delete(f"/v1/files/{file_id}", headers=AUTH)
    assert dele.status_code == 409
    err = dele.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert err["code"] == "file_in_use"
    assert err["param"] is None
    assert file_id in err["message"]

    # Row still present.
    fetched = await db_session.get(FileObject, file_id)
    assert fetched is not None


@pytest.mark.asyncio
async def test_delete_allowed_when_batch_is_terminal(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    body = _lines(1)
    up = await client.post(
        "/v1/files",
        headers=AUTH,
        files={"file": ("in.jsonl", body, "application/octet-stream")},
        data={"purpose": "batch"},
    )
    file_id = up.json()["id"]

    batch = Batch(
        endpoint="/v1/chat/completions",
        input_file_id=file_id,
        status="completed",
    )
    db_session.add(batch)
    await db_session.commit()

    dele = await client.delete(f"/v1/files/{file_id}", headers=AUTH)
    assert dele.status_code == 200
    assert dele.json() == {"id": file_id, "object": "file", "deleted": True}


# --- auth guard -------------------------------------------------------------


@pytest.mark.asyncio
async def test_files_routes_require_bearer(client: httpx.AsyncClient) -> None:
    """All /v1/files routes require auth (spec §5)."""
    for method, path in [
        ("GET", "/v1/files"),
        ("POST", "/v1/files"),
        ("GET", "/v1/files/file_x"),
        ("GET", "/v1/files/file_x/content"),
        ("DELETE", "/v1/files/file_x"),
    ]:
        resp = await client.request(method, path)
        assert resp.status_code == 401, (method, path)
        assert resp.json()["error"]["code"] in (
            "missing_authorization",
            "invalid_api_key",
        )
