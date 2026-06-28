"""Async filesystem layer under ``STORAGE_DIR`` (spec §4; plan T6).

Layout::

    {root}/input/{file_id}.jsonl
    {root}/output/{file_id}.jsonl
    {root}/error/{file_id}.jsonl

Persistence guarantees:
  - Uploads (``write_input_stream``) and per-line assembly
    (``LineWriter.finalize``) write to ``{path}.tmp`` and then ``os.replace``
    the tmp into the final path. ``os.replace`` is atomic on the same
    filesystem (Linux), so concurrent readers always observe either no file or
    a complete JSONL — never a half-written one.
  - On overrun (size or line cap) the partial ``.tmp`` is removed so a later
    retry or a different upload never observes a partial artefact.

This module owns only byte/line IO; the ``files`` table lives in T7 and the
``batch_lines`` rows in T10.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal, Protocol

import aiofiles
import structlog

from batch_llm_api.errors import PayloadTooLargeError

log = structlog.get_logger(__name__)

FileKind = Literal["input", "output", "error"]
_KNOWN_KINDS: frozenset[str] = frozenset({"input", "output", "error"})
# Maps a stored/DB ``files.purpose`` value to the on-disk kind directory.
# ``batch_error`` folds onto ``output`` on retrieval? No — the spec stores
# error JSONL separately under ``error/``; only the wire ``purpose`` encoder
# (T3 schemas) folds ``batch_error`` to ``batch_output`` for SDK compatibility.
_PURPOSE_TO_KIND: dict[str, FileKind] = {
    "batch": "input",
    "batch_output": "output",
    "batch_error": "error",
}
_READ_CHUNK = 64 * 1024
_storage_singleton: Storage | None = None


class _AsyncFileLike(Protocol):
    """Subset of the aiofiles handle used by ``LineWriter``.

    aiofiles' own handle type isn't directly importable, so we bind to the
    operations exercised here and let mypy verify them against the real
    handle returned by ``aiofiles.open``.
    """

    async def write(self, data: bytes) -> int: ...
    async def close(self) -> None: ...
    @property
    def closed(self) -> bool: ...


class StorageLimits:
    """Hard ingress caps enforced at upload time (spec §6)."""

    __slots__ = ("max_bytes", "max_lines")

    def __init__(self, max_bytes: int, max_lines: int) -> None:
        self.max_bytes = max_bytes
        self.max_lines = max_lines


class Storage:
    """Async FS layer over ``STORAGE_DIR`` (spec §4 file layout)."""

    def __init__(self, root: Path, limits: StorageLimits) -> None:
        self._root = Path(root)
        self._limits = limits

    # -------------------------------------------------------------------------
    # Directory bootstrap & path resolution
    async def ensure_dirs(self) -> None:
        for kind in _KNOWN_KINDS:
            await _mkdir_p(self._kind_dir(kind))

    def _kind_dir(self, kind: str) -> Path:
        if kind not in _KNOWN_KINDS:
            raise ValueError(f"unknown file kind: {kind!r}")
        return self._root / kind

    def final_path(self, file_id: str, kind: FileKind) -> Path:
        return self._kind_dir(kind) / f"{file_id}.jsonl"

    def tmp_path(self, file_id: str, kind: FileKind) -> Path:
        return self._kind_dir(kind) / f"{file_id}.jsonl.tmp"

    # -------------------------------------------------------------------------
    # Streaming upload → input/{file_id}.jsonl with size/line caps (413)
    async def write_input_stream(
        self, file_id: str, stream: AsyncIterator[bytes]
    ) -> tuple[int, int]:
        """Persist an upload stream to ``input/{file_id}.jsonl`` atomically.

        Enforces ``MAX_FILE_SIZE_MB`` (cumulative bytes) and
        ``MAX_LINES_PER_BATCH`` (newline count) while streaming; on overrun
        raises ``PayloadTooLargeError`` (413) and removes the partial ``.tmp``
        so a later upload never inherits a half-written file.

        Returns ``(bytes_written, line_count)`` so T7 can populate
        ``files.bytes`` and T10 can size its per-row insert.
        """
        tmp = self.tmp_path(file_id, "input")
        final = self.final_path(file_id, "input")
        # A stale ``.tmp`` from a previous failed attempt must not bleed into
        # this attempt's size accounting — start from scratch.
        await _safely_remove(tmp)

        total_bytes = 0
        total_lines = 0
        try:
            async with aiofiles.open(tmp, "wb") as f:
                async for chunk in stream:
                    total_bytes += len(chunk)
                    if total_bytes > self._limits.max_bytes:
                        raise PayloadTooLargeError(
                            f"Upload exceeds MAX_FILE_SIZE_MB ({self._limits.max_bytes} bytes).",
                            code="file_too_large",
                        )
                    total_lines += chunk.count(b"\n")
                    if total_lines > self._limits.max_lines:
                        raise PayloadTooLargeError(
                            f"Upload exceeds MAX_LINES_PER_BATCH ({self._limits.max_lines} lines).",
                            code="file_too_large",
                        )
                    await f.write(chunk)
        except BaseException:
            # Best-effort cleanup of the partial tmp; never mask the original.
            await _safely_remove(tmp)
            raise

        os.replace(tmp, final)
        log.info(
            "storage.input.persisted",
            file_id=file_id,
            bytes_=total_bytes,
            lines=total_lines,
        )
        return total_bytes, total_lines

    # -------------------------------------------------------------------------
    # Read-back
    async def read_lines(self, file_id: str, kind: FileKind) -> AsyncIterator[str]:
        """Yield JSONL lines (newline-stripped) from ``{kind}/{file_id}.jsonl``."""
        path = self.final_path(file_id, kind)
        async with aiofiles.open(path, encoding="utf-8") as f:
            async for raw in f:
                # Drop trailing newline; keep internal bytes verbatim so T10
                # can json.loads them without surprise whitespace.
                yield raw.rstrip("\n")

    async def read_bytes(self, file_id: str, kind: FileKind) -> AsyncIterator[bytes]:
        """Stream ``{kind}/{file_id}.jsonl`` in 64 KiB chunks (``files.content``)."""
        path = self.final_path(file_id, kind)
        async with aiofiles.open(path, "rb") as f:
            while True:
                chunk = await f.read(_READ_CHUNK)
                if not chunk:
                    return
                yield chunk

    # -------------------------------------------------------------------------
    # Per-line append writer with atomic finalize (T13 output/error assembly)
    def open_writer(self, file_id: str, kind: FileKind) -> LineWriter:
        """Open a per-line append writer backed by ``{kind}/{file_id}.jsonl.tmp``.

        Lines append as they resolve (spec §6: 'Append-per-line as responses
        arrive, not buffered in memory'). ``finalize()`` atomically renames
        the ``.tmp`` into place; ``discard()`` removes it. Designed for use
        as ``async with storage.open_writer(...) as w:`` — premature exit
        always discards so a partial file is never visible at the final path.
        """
        return LineWriter(self.tmp_path(file_id, kind), self.final_path(file_id, kind))

    # -------------------------------------------------------------------------
    # Delete
    async def delete(self, file_id: str, kind: FileKind) -> None:
        """Remove a stored file (input/output/error).

        Idempotent: a missing file is not an error (T7 may delete a file
        whose bytes never landed on disk for the same rows-reference story).
        Also sweeps any lingering ``.tmp`` so a never-finalized attempt can't
        hold space after a delete.
        """
        await _safely_remove(self.final_path(file_id, kind))
        await _safely_remove(self.tmp_path(file_id, kind))


class LineWriter:
    """Append-per-line writer with atomic finalize (spec §6).

    Use either via the ``async with`` message catalog contract or by calling
    ``open()`` / ``finalize()`` manually in tight loops where the ``with``
    frame would block the worker. Pattern in dispatch::

        writer = storage.open_writer(file_id, "output")
        try:
            for line in resolved_lines:
                await writer.append(line + "\\n")
            await writer.finalize()
        except Exception:
            await writer.discard()
            raise
    """

    def __init__(self, tmp_path: Path, final_path: Path) -> None:
        self._tmp = tmp_path
        self._final = final_path
        self._f: _AsyncFileLike | None = None
        self._finalized = False

    async def __aenter__(self) -> LineWriter:
        await self.open()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        # Abandoned writers discard: a half-written output file must never
        # appear at the final path.
        if not self._finalized:
            await self.discard()

    async def open(self) -> None:
        await _mkdir_p(self._tmp.parent)
        self._f = await aiofiles.open(self._tmp, "ab")

    async def append(self, line: str) -> None:
        if self._f is None:
            raise RuntimeError("LineWriter not opened")
        await self._f.write(line.encode("utf-8"))

    async def finalize(self) -> Path:
        """Close the tmp and ``os.replace`` it into the final path."""
        if self._f is None:
            raise RuntimeError("LineWriter not opened")
        if self._f.closed:
            raise RuntimeError("LineWriter already closed")
        await self._f.close()
        os.replace(self._tmp, self._final)
        self._finalized = True
        log.info("storage.finalized", path=str(self._final))
        return self._final

    async def discard(self) -> None:
        if self._f is not None and not self._f.closed:
            await self._f.close()
        await _safely_remove(self._tmp)


async def _safely_remove(path: Path) -> None:
    """Best-effort async remove that ignores a missing file (idempotent).

    A remove failure on a present file is logged but not re-raised — callers
    in cleanup paths (overrun cleanup, ``LineWriter.discard``) cannot recover
    meaningfully from a chmod/IO error and should never mask the original
    cause they're cleaning up after.
    """
    import aiofiles.os as aios

    try:
        await aios.remove(str(path))
    except FileNotFoundError:
        return
    except OSError as exc:
        log.warning("storage.remove_failed", path=str(path), error=str(exc))


async def _mkdir_p(path: Path) -> None:
    """``mkdir -p`` via ``aiofiles.os.makedirs`` (parents + exist_ok).

    Defining the import once here keeps the call sites tidy and lets the
    tests monkeypatch the helper if they ever need to inject FS failures.
    """
    import aiofiles.os as aios

    await aios.makedirs(str(path), exist_ok=True)


def get_storage() -> Storage:
    """FastAPI dependency returning the process-wide ``Storage`` singleton.

    Built lazily from ``settings.storage_dir`` / ``max_file_size_mb`` /
    ``max_lines_per_batch``; the first call constructs it, subsequent calls
    return the same instance. ``ensure_dirs`` is invoked by the app lifespan
    so directories exist before the first request, but tests typically call
    ``ensure_dirs`` themselves on their own tmp-backed instance and override
    this dependency via ``app.dependency_overrides[get_storage]``.
    """
    global _storage_singleton
    if _storage_singleton is None:
        from batch_llm_api.config import settings

        _storage_singleton = Storage(
            Path(settings.storage_dir),
            StorageLimits(
                max_bytes=settings.max_file_size_mb * 1024 * 1024,
                max_lines=settings.max_lines_per_batch,
            ),
        )
    return _storage_singleton


def kind_for_purpose(purpose: str) -> FileKind:
    """Resolve an on-disk kind directory from a stored ``files.purpose``.

    ``batch_error`` maps to the ``error/`` directory even though the wire
    encoder folds it onto ``batch_output`` (T3 schemas) — the disk layout
    keeps the error JSONL separate so internal/admin queries can find it.
    """
    kind = _PURPOSE_TO_KIND.get(purpose)
    if kind is None:
        raise ValueError(f"unknown purpose: {purpose!r}")
    return kind


__all__ = [
    "FileKind",
    "LineWriter",
    "Storage",
    "StorageLimits",
    "get_storage",
    "kind_for_purpose",
]
