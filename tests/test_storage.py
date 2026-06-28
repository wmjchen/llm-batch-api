"""Local filesystem storage layer ('storage.py') — plan T6.

Covers the four ACs from the plan:
  - stream-upload round-trips (persist input, read back identical bytes/lines),
  - cumulative byte cap (``MAX_FILE_SIZE_MB``) raises ``PayloadTooLargeError``
    mid-stream,
  - line-count cap (``MAX_LINES_PER_BATCH``) raises ``PayloadTooLargeError``,
  - ``LineWriter.finalize()`` atomically renames ``.tmp`` → ``.jsonl`` so a
    partial output is never visible.

Plus the darker corners the AGENTS.md testing rules ask for: idempotent
``ensure_dirs``, idempotent delete (missing-is-not-error), and explicit
``discard()`` behaviour so an abandoned writer cannot leave a stray ``.tmp``
that a later finalize would (wrongly) consume as already-final data.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from batch_llm_api.errors import PayloadTooLargeError
from batch_llm_api.storage import Storage, StorageLimits

# --- fixtures ----------------------------------------------------------------


def _make_storage(tmp_path: Path, *, max_bytes: int, max_lines: int) -> Storage:
    return Storage(tmp_path / "storage", StorageLimits(max_bytes, max_lines))


async def _aiter(chunks: list[bytes]) -> AsyncIterator[bytes]:
    for c in chunks:
        yield c


# --- ensure_dirs is idempotent -----------------------------------------------


@pytest.mark.asyncio
async def test_ensure_dirs_creates_subdirs_and_is_idempotent(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path, max_bytes=10_000_000, max_lines=10_000)
    await storage.ensure_dirs()
    await storage.ensure_dirs()  # second call is a no-op
    for kind in ("input", "output", "error"):
        assert (tmp_path / "storage" / kind).is_dir()


# --- upload round-trips ------------------------------------------------------


@pytest.mark.asyncio
async def test_write_input_stream_persists_and_reads_back_lines(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path, max_bytes=10_000_000, max_lines=10_000)
    await storage.ensure_dirs()

    line_a = b'{"custom_id":"a","method":"POST","url":"/v1/chat/completions","body":{}}'
    line_b = b'{"custom_id":"b","method":"POST","url":"/v1/chat/completions","body":{}}'
    body = line_a + b"\n" + line_b + b"\n"
    chunks = [body[:10], body[10:50], body[50:]]  # arbitrary split points

    nbytes, nlines = await storage.write_input_stream("file-1", _aiter(chunks))

    assert nbytes == len(body)
    assert nlines == 2

    # read-lines yields decoded, newline-stripped rows verbatim
    got = [s async for s in storage.read_lines("file-1", "input")]
    assert got == [line_a.decode(), line_b.decode()]

    # read-bytes yields the original bytes
    got_b = b"".join([b async for b in storage.read_bytes("file-1", "input")])
    assert got_b == body


@pytest.mark.asyncio
async def test_write_input_stream_replaces_stale_tmp_before_write(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path, max_bytes=10_000_000, max_lines=10_000)
    await storage.ensure_dirs()
    # Simulate leftovers from a previously failed attempt.
    stale = storage.tmp_path("file-1", "input")
    stale.write_bytes(b"GARBAGE FROM A CRASHED PREVIOUS UPLOAD\n")
    await storage.write_input_stream("file-1", _aiter([b'{"x":1}\n']))
    got = [s async for s in storage.read_lines("file-1", "input")]
    assert got == ['{"x":1}']
    assert not storage.tmp_path("file-1", "input").exists()


# --- 413 size cap ------------------------------------------------------------


@pytest.mark.asyncio
async def test_oversize_upload_raises_413_mid_stream_and_removes_tmp(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path, max_bytes=32, max_lines=10_000)
    await storage.ensure_dirs()
    # 32-byte cap with this 64-byte stream overruns on the second chunk;
    # assert the file is not left as a stray .tmp.
    chunks = [b"x" * 16, b"x" * 16, b"x" * 16]
    with pytest.raises(PayloadTooLargeError) as ei:
        await storage.write_input_stream("big", _aiter(chunks))
    assert ei.value.status_code == 413
    assert ei.value.code == "file_too_large"
    # No final artefact may appear after an overrun.
    assert not storage.final_path("big", "input").exists()
    assert not storage.tmp_path("big", "input").exists()


# --- 413 line-count cap ------------------------------------------------------


@pytest.mark.asyncio
async def test_overlong_upload_raises_413_and_removes_tmp(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path, max_bytes=10_000_000, max_lines=3)
    await storage.ensure_dirs()
    # 4 newline-terminated lines vs a 3-line cap.
    body = b'{"x":1}\n{"x":2}\n{"x":3}\n{"x":4}\n'
    chunks = [body[:8], body[8:]]
    with pytest.raises(PayloadTooLargeError) as ei:
        await storage.write_input_stream("many", _aiter(chunks))
    assert ei.value.status_code == 413
    assert ei.value.code == "file_too_large"
    assert not storage.final_path("many", "input").exists()
    assert not storage.tmp_path("many", "input").exists()


# --- LineWriter: append + atomic finalize ------------------------------------


@pytest.mark.asyncio
async def test_line_writer_appends_and_finalizes_atomically(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path, max_bytes=10_000_000, max_lines=10_000)
    await storage.ensure_dirs()
    async with storage.open_writer("out-1", "output") as w:
        await w.append('{"custom_id":"a","response":{}}\n')
        await w.append('{"custom_id":"b","response":{}}\n')
        final_path = await w.finalize()
    # Finalize replaced the tmp; the final file is on disk and the tmp is gone.
    assert final_path == storage.final_path("out-1", "output")
    assert final_path.exists()
    assert not storage.tmp_path("out-1", "output").exists()

    got = b"".join([b async for b in storage.read_bytes("out-1", "output")])
    assert got == (b'{"custom_id":"a","response":{}}\n{"custom_id":"b","response":{}}\n')


@pytest.mark.asyncio
async def test_line_writer_discard_removes_tmp(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path, max_bytes=10_000_000, max_lines=10_000)
    await storage.ensure_dirs()
    async with storage.open_writer("err-1", "error") as w:
        await w.append('{"custom_id":"a","error":{}}\n')
        # exit without finalize — `__aexit__` must discard the tmp
    assert not storage.tmp_path("err-1", "error").exists()
    assert not storage.final_path("err-1", "error").exists()


@pytest.mark.asyncio
async def test_line_writer_premature_exit_via_exception_discards(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path, max_bytes=10_000_000, max_lines=10_000)
    await storage.ensure_dirs()
    with pytest.raises(RuntimeError, match="boom"):
        async with storage.open_writer("y", "output") as w:
            await w.append('{"x":1}\n')
            raise RuntimeError("boom")
    assert not storage.tmp_path("y", "output").exists()
    assert not storage.final_path("y", "output").exists()


@pytest.mark.asyncio
async def test_line_writer_explicit_discard_cleans_tmp(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path, max_bytes=10_000_000, max_lines=10_000)
    await storage.ensure_dirs()
    w = storage.open_writer("z", "output")
    try:
        await w.open()
        await w.append('{"x":1}\n')
    finally:
        await w.discard()
    assert not storage.tmp_path("z", "output").exists()
    assert not storage.final_path("z", "output").exists()


# --- delete is idempotent ----------------------------------------------------


@pytest.mark.asyncio
async def test_delete_missing_file_is_idempotent(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path, max_bytes=10_000_000, max_lines=10_000)
    await storage.ensure_dirs()
    # No file was ever written; delete must not raise.
    await storage.delete("never-existed", "input")
    await storage.delete("never-existed", "output")
    await storage.delete("never-existed", "error")


@pytest.mark.asyncio
async def test_delete_removes_input_and_leftover_tmp(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path, max_bytes=10_000_000, max_lines=10_000)
    await storage.ensure_dirs()
    await storage.write_input_stream("good", _aiter([b'{"a":1}\n']))
    # And leave a stray .tmp for the output kind to exercise the cleanup path.
    storage.tmp_path("good", "output").write_bytes(b"stray")
    await storage.delete("good", "input")
    await storage.delete("good", "output")
    assert not storage.final_path("good", "input").exists()
    assert not storage.tmp_path("good", "output").exists()
