"""Output/error JSONL assembly + batch completion (spec §3 step 10; plan T13).

Invoked by the worker (``dispatch/worker.py``) once every ``batch_line`` in a
batch is resolved (``completed`` / ``failed`` / ``cancelled``).  The batch is
already ``finalizing`` (the worker transitioned it just before calling here);
this module owns the rest of the finalize-to-completed sequence:

  1. Stream-assemble ``output/{file_id}.jsonl`` — one OpenAI-shaped line per
     ``completed`` batch_line (append-per-line, atomic ``os.replace`` at the
     end so readers never see a partial file).
  2. Stream-assemble ``error/{file_id}.jsonl`` likewise when any line failed.
     An all-completed batch never creates an error file (``error_file_id``
     stays ``None``); OpenAI semantics: the error file is present iff a batch
     had ≥1 failed request.
  3. Insert ``FileObject`` rows (``purpose=batch_output`` / ``batch_error``,
     ``status=processed``) backed by the finalized files.
  4. Set ``batch.output_file_id`` / ``error_file_id`` and populate
     ``request_counts_{total,completed,failed}``.
  5. Transition ``finalizing → completed`` (guarded atomic in ``state.py``).

The per-line response/error payloads were recorded on ``batch_line`` by
``dispatch.dispatch_line`` in the OpenAI output-envelope shape, so finalize
only projects rows into JSONL — no re-hitting the upstream, no in-memory
buffering of the whole batch.

Output line shape (verified against OpenAI Batch docs)::

    {"id":"batch_req_…","custom_id":"req-0",
     "response":{"status_code":200,"request_id":"req_…","body":{…}},
     "error":null}

Error line shape::

    {"id":"batch_req_…","custom_id":"req-1",
     "response":null,
     "error":{"code":"…","message":"…"}}

Transactional contract: the files are finalized (atomic rename) **before**
the DB write committing the ``FileObject`` rows + ``batch_to_completed``.  If
the DB commit fails, the batch stays ``finalizing`` and the files are orphaned
on disk (acceptable — no partial DB state, no caller-visible ``completed`` on a
half-recorded batch).  The state machine has no ``finalizing → failed`` edge by
design (spec §3); a crashed finalize leaves the batch ``finalizing`` for the
operator to reconcile.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from batch_llm_api.dispatch import state
from batch_llm_api.models import Batch, BatchLine, FileObject, _gen_id
from batch_llm_api.storage import Storage

log = structlog.get_logger(__name__)


async def finalize_batch(
    session: AsyncSession,
    batch_id: str,
    storage: Storage,
    *,
    now: datetime | None = None,
) -> None:
    """Assemble output/error JSONL, record file rows, transition → completed.

    The batch must already be ``finalizing`` (the worker flips it before
    calling this).  Reads ``batch_lines`` ordered by ``line_no`` and streams
    each resolved line to the appropriate writer; aborted runs discard the
    in-progress ``.tmp`` files so no partial artifact reaches the final path.
    Re-entrant: a batch no longer ``finalizing`` (e.g. a duplicate call after
    success) is a no-op — the guarded ``finalizing → completed`` contract owns
    the transition; we won't write a second pair of files or shift the batch's
    file ids out from under committed state.
    """
    # Pre-check: only finalize when the batch is still ``finalizing``.  This
    # also makes duplicate/re-entrant calls idempotent — without it, the
    # second call would mint new file ids, write orphaned JSONL, and clobber
    # the batch row even though the guarded transition no-ops.
    batch_pre = await session.get(Batch, batch_id)
    if batch_pre is None:
        log.warning("finalize.batch_missing", batch_id=batch_id)
        return
    if batch_pre.status != "finalizing":
        log.info(
            "finalize.skip_not_finalizing",
            batch_id=batch_id,
            status=batch_pre.status,
        )
        return

    ts = now if now is not None else datetime.now(tz=UTC)

    output_id = _gen_id("file")
    error_id = _gen_id("file")  # only persisted if a failed line is found

    out_writer = storage.open_writer(output_id, "output")
    err_writer = storage.open_writer(error_id, "error")
    await out_writer.open()
    await err_writer.open()
    try:
        # Stream-completed/failed lines; cancelled lines appear in neither
        # file — a cancelled request wasn't processed by the upstream.
        total = completed = failed = 0
        async for line in _iter_lines(session, batch_id):
            if line.status == "completed":
                await out_writer.append(_output_line(line))
                completed += 1
            elif line.status == "failed":
                await err_writer.append(_error_line(line))
                failed += 1
            total += 1
            # ``cancelled`` lines count toward ``total`` but appear in no file.
        out_path = await out_writer.finalize()
        if failed:
            err_path = await err_writer.finalize()
        else:
            await err_writer.discard()
            err_path = None
    except BaseException:
        await out_writer.discard()
        await err_writer.discard()
        raise

    # Insert a FileObject row for the output file — always present.  OpenAI
    # emits an (empty) output file even when every line failed, so callers can
    # always fetch ``output_file_id``.
    out_size = _file_size(out_path)
    session.add(
        FileObject(
            id=output_id,
            bytes=out_size,
            filename=f"{batch_id}.jsonl",
            purpose="batch_output",
            status="processed",
            content_path=str(out_path),
        )
    )
    error_id_to_persist: str | None = None
    if failed:
        err_size = _file_size(err_path)
        session.add(
            FileObject(
                id=error_id,
                bytes=err_size,
                filename=f"{batch_id}.jsonl",
                purpose="batch_error",
                status="processed",
                content_path=str(err_path),
            )
        )
        error_id_to_persist = error_id

    # Update the batch row with the new file ids + counts, then run the
    # guarded ``finalizing → completed`` transition in the same transaction.
    # The batch is ``finalizing`` and the worker owns it, so no concurrent
    # dispatcher can race the transition.
    batch = await session.get(Batch, batch_id)
    if batch is not None:
        batch.output_file_id = output_id
        batch.error_file_id = error_id_to_persist
        batch.request_counts_total = total
        batch.request_counts_completed = completed
        batch.request_counts_failed = failed
        await session.commit()

    ok = await state.batch_to_completed(session, batch_id, now=ts)
    if ok:
        log.info(
            "worker.batch_completed",
            batch_id=batch_id,
            total=total,
            completed=completed,
            failed=failed,
            output_file_id=output_id,
            error_file_id=error_id_to_persist,
        )
    # ok=False would mean the batch wasn't ``finalizing`` — someone else moved
    # it; the state guard logs the illegal transition, so we don't duplicate.


# --------------------------------------------------------------------------- #
# Streaming + projection helpers
# --------------------------------------------------------------------------- #


async def _iter_lines(
    session: AsyncSession,
    batch_id: str,
) -> AsyncIterator[BatchLine]:
    """Yield ``batch_lines`` for a batch ordered by ``line_no`` (streaming).

    Uses ``AsyncSession.stream()`` so a fat batch doesn't materialize every
    row in memory — finalize stays constant-memory in the number of lines
    (spec §6: append-per-line as responses arrive, not buffered).
    """
    stmt = select(BatchLine).where(BatchLine.batch_id == batch_id).order_by(BatchLine.line_no)
    result = await session.stream(stmt)
    async for row in result.scalars():
        yield row


def _output_line(line: BatchLine) -> str:
    """Serialize a completed line to the OpenAI ``batch_results.jsonl`` shape."""
    return (
        json.dumps(
            {
                "id": line.id,
                "custom_id": line.custom_id,
                "response": line.response,
                "error": None,
            },
            ensure_ascii=False,
        )
        + "\n"
    )


def _error_line(line: BatchLine) -> str:
    """Serialize a failed line to the OpenAI ``batch_errors.jsonl`` shape."""
    return (
        json.dumps(
            {
                "id": line.id,
                "custom_id": line.custom_id,
                "response": None,
                "error": line.error,
            },
            ensure_ascii=False,
        )
        + "\n"
    )


def _file_size(path: Path | None) -> int:
    """Return file size in bytes, 0 if the path isn't present (defensive)."""
    if path is None:
        return 0
    try:
        return path.stat().st_size
    except OSError:
        return 0


__all__ = ["finalize_batch"]
