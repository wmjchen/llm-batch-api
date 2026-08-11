"""Batches API — ``POST /v1/batches`` create endpoint (spec §3; plan T10).

Implements the create-only flow per spec §3 steps 1-5 and the spec §6 idempotency
edge case:

  - Resolve ``input_file_id`` → file row; must exist, ``purpose=batch``, status
    ``uploaded`` or ``processed``. Uploads are atomic in v1 (T6 streams +
    ``os.replace``), so an ``uploaded`` file is already byte-ready for use;
    the spec's "is processed" wording (§3) is satisfied because file processing
    is synchronous rather than async-pending.
  - ``completion_window`` must be ``"24h"`` (schema-enforced via ``Literal``).
  - Parse each JSONL line; collect per-line errors (malformed JSON, missing
    required fields). Spec §3 step 2: "fail the whole batch at validation if
    **any** line is malformed" — so a single bad line flips the batch to
    ``status=failed`` with ``errors.data`` listing offending line numbers
    (1-indexed) and no ``batch_lines`` rows. Single-line resilience is a
    dispatch-time behavior (T12), not a create-time one (AGENTS.md §6).
  - Resolve ``body.model`` per line via the provider registry; require
    ``/`` prefix and known provider, else 400 ``invalid_request_error``
    (``param=model``). This 400 happens BEFORE any batch row is persisted so
    there is no half-batch state to roll back (spec §6 / spec §7).
  - Idempotency-Key (optional header): within-TTL match → return the existing
    batch; expired → treat as not present (delete the stale row); body-hash
    mismatch → 409 (spec §6 / spec §1).
  - Body hash = SHA-256 of canonical JSON (sorted keys, no whitespace) over
    the full request body incl. ``input_file_id`` (spec §6 / AGENTS.md §7).
  - Persist one ``batches`` row (``status=validating``) + one ``batch_lines``
    row per parsed line, then write the idempotency record. The dispatcher
    (T12) flips ``validating → in_progress`` on pickup; that's not done here.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Depends, Header, Query
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from batch_llm_api.auth import require_api_key
from batch_llm_api.config import settings
from batch_llm_api.db import get_db_session
from batch_llm_api.dispatch.state import (
    batch_to_cancelled,
    batch_to_cancelling,
    cancel_remaining_pending,
    clear_paused,
)
from batch_llm_api.errors import BadRequestError, ConflictError, NotFoundError, PayloadTooLargeError
from batch_llm_api.limiters import SystemClock
from batch_llm_api.models import Batch, BatchLine, FileObject, Idempotency
from batch_llm_api.providers import get_registry
from batch_llm_api.schemas import Batch as BatchSchema
from batch_llm_api.schemas import (
    BatchCreate,
    BatchErrorItem,
    BatchErrors,
    BatchInputLine,
    BatchList,
)
from batch_llm_api.storage import Storage, get_storage

log = structlog.get_logger(__name__)

router = APIRouter(
    prefix="/v1/batches",
    tags=["batches"],
    dependencies=[Depends(require_api_key)],
)

DBSession = Annotated[AsyncSession, Depends(get_db_session)]
StorageDep = Annotated[Storage, Depends(get_storage)]

# Spec §6 accepted completion window is ``24h`` only → 24h window for ``expires_at``.
_COMPLETION_WINDOW_HOURS = 24
# Required fields on a Batch input line per spec §3 step 2 (mirrors BatchInputLine).
_REQUIRED_LINE_FIELDS: tuple[str, ...] = ("custom_id", "method", "url", "body")


# --------------------------------------------------------------------------- #
# Canonical body hash (spec §6 / AGENTS.md §7 idempotency rules)
# --------------------------------------------------------------------------- #


def _canonical_hash(body_dict: dict[str, Any]) -> str:
    """SHA-256 hex of canonical JSON (sorted keys, no whitespace).

    Pydantic's ``model_dump(mode="json")`` normalizes a parsed body into a dict
    of the declared fields only (``extra="forbid"`` rejects unknowns upstream),
    so two requests that differ only in field order — or in ``metadata: null``
    vs absent ``metadata`` — hash identically. Bytes-wise different but
    semantically equal bodies collapse, which matches "same key + same body"
    semantics a caller reasonably expects.
    """
    canonical = json.dumps(body_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Idempotency lookup / insert
# --------------------------------------------------------------------------- #


async def _lookup_idempotency(
    db: AsyncSession,
    key: str,
    now: datetime,
) -> tuple[Idempotency, Batch] | None:
    """Resolve an in-TTL idempotency record to its batch.

    Returns ``None`` for: missing key, expired row, or stale row whose batch was
    deleted. An expired/stale row is removed from the DB so the subsequent
    insert doesn't trip the unique constraint on ``key``; that delete rides the
    route's transaction (committed at the end, rolled back if the route raises).
    """
    row = await db.get(Idempotency, key)
    if row is None:
        return None
    if row.expires_at <= now:
        await db.delete(row)
        await db.flush()
        return None
    batch = await db.get(Batch, row.batch_id)
    if batch is None:
        # Stale pointer: idempotency record outlived its batch. Clean up rather
        # than 500 on a dangling reference.
        await db.delete(row)
        await db.flush()
        return None
    return row, batch


async def _commit_with_idempotency_claim(
    db: AsyncSession,
    *,
    batch_row: Batch,
    idempotency_key: str | None,
    body_hash: str,
    now: datetime,
) -> Batch:
    """Commit the pending batch while claiming the key first-writer-wins.

    The initial ``_lookup_idempotency`` short-circuit misses a truly
    concurrent create: two requests can both pass the lookup and both build a
    batch. The ``INSERT … ON CONFLICT DO NOTHING`` is the arbiter — the
    loser's INSERT blocks on the winner's uncommitted unique-index entry and
    then returns no rows, instead of dying on the constraint at commit time.
    The loser rolls back its half-built batch and re-resolves the committed
    winner (now visible to this session) under the usual same-key semantics.
    """
    if idempotency_key is None:
        await db.commit()
        await db.refresh(batch_row)
        return batch_row

    claim = (
        pg_insert(Idempotency)
        .values(
            key=idempotency_key,
            batch_id=batch_row.id,
            body_hash=body_hash,
            created_at=now,
            expires_at=now + timedelta(hours=settings.idempotency_ttl_hours),
        )
        .on_conflict_do_nothing(index_elements=["key"])
        .returning(Idempotency.key)
    )
    claimed = (await db.execute(claim)).scalar_one_or_none()
    if claimed is not None:
        await db.commit()
        await db.refresh(batch_row)
        return batch_row

    # Lost the race — ON CONFLICT blocks until the competing transaction ends,
    # so the winner's row is committed and visible to the re-read below. The
    # winner cannot be its post-commit-delete self: idempotency rows are
    # TTL-cleaned, and the claim only collides with a fresh winner.
    await db.rollback()
    winner = await db.get(Idempotency, idempotency_key)
    if winner is None:
        # The competing transaction rolled back; nothing claimed the key and
        # our batch went with it. Surface as a conflict rather than retrying
        # silently — the caller's retry wins cleanly.
        raise ConflictError(
            "Concurrent idempotent create aborted; retry the request.",
            code="idempotency_key_conflict",
            param="idempotency_key",
        )
    if winner.body_hash != body_hash:
        raise ConflictError(
            "Idempotency key already in use with a different request body.",
            code="idempotency_key_conflict",
            param="idempotency_key",
        )
    winner_batch = await db.get(Batch, winner.batch_id)
    assert winner_batch is not None  # FK target; batches are never deleted in v1
    return winner_batch


# --------------------------------------------------------------------------- #
# Input file parsing & per-line validation
# --------------------------------------------------------------------------- #


def _line_validation_error(line_no: int, exc: ValidationError) -> BatchErrorItem:
    """Compact error item for a line that failed JSON parse or schema validation.

    Pydantic's ``ValidationError`` string is multi-line and verbose; for a wire
    response we surface the first error location + type so a caller can fix the
    offending line without flooding the JSONB payload.
    """
    try:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first.get("loc", ()))
        msg = first.get("msg", "validation error")
        detail = f"{msg} (at {loc})" if loc else msg
    except (IndexError, KeyError):
        detail = str(exc).split("\n", 1)[0]
    return BatchErrorItem(
        code="invalid_request",
        line=line_no,
        message=f"Line {line_no}: {detail}",
    )


async def _parse_input_lines(
    storage: Storage,
    file_id: str,
    max_lines: int,
) -> tuple[list[BatchInputLine], list[BatchErrorItem]]:
    """Stream-parse an input JSONL file into validated ``BatchInputLine`` objects.

    Returns ``(parsed, errors)``. ``parsed`` is non-empty iff every line parsed
    cleanly; ``errors`` is non-empty iff at least one line was malformed JSON
    or failed schema validation. Both are empty only when the file itself is
    empty (caller raises ``BadRequestError`` for that case).

    Re-enforces ``MAX_LINES_PER_BATCH`` defensively during parse: T6 already
    caps line count at upload time, but a hand-edited file row pointing at an
    over-long artifact (or a config bump after upload) must still trip 413 here
    so the dispatcher never inherits an oversized batch.
    """
    parsed: list[BatchInputLine] = []
    errors: list[BatchErrorItem] = []
    line_no = 0
    async for raw in storage.read_lines(file_id, "input"):
        line_no += 1
        if line_no > max_lines:
            raise PayloadTooLargeError(
                f"Input file exceeds MAX_LINES_PER_BATCH ({max_lines} lines).",
                code="file_too_large",
            )
        # ``read_lines`` strips the trailing newline; a JSONL file with a final
        # blank line yields "" here, and pydantic's ``model_validate_json``
        # raises a JSONDecodeError-shaped ValidationError — surface that as a
        # malformed-line error rather than treating it as a successful empty
        # line, consistent with spec §3 "fail the whole batch at validation".
        try:
            parsed.append(BatchInputLine.model_validate_json(raw))
        except ValidationError as exc:
            errors.append(_line_validation_error(line_no, exc))
    return parsed, errors


# --------------------------------------------------------------------------- #
# Per-line model resolution (raises 400 on missing/bad provider prefix)
# --------------------------------------------------------------------------- #


def _resolve_model_for_line(
    line: BatchInputLine, known_providers: frozenset[str]
) -> tuple[str, str]:
    """Split ``line.body.model`` into ``(provider, upstream_model)``.

    Raises ``BadRequestError`` (``param=model``) when the body has no ``model``
    key, the prefix is missing, the upstream half is empty, or the provider is
    unknown to the registry. Per spec §7, models without ``/`` are rejected at
    create time with a 400 — this is a hard reject, NOT a fail-at-validation
    row, so callers must invoke this only after the per-line parsing phase and
    before persisting the batch row.
    """
    model = line.body.get("model")
    if not isinstance(model, str) or not model:
        raise BadRequestError(
            "Batch line body is missing the 'model' field.",
            param="model",
            code="invalid_model",
        )
    provider_key, sep, upstream_model = model.partition("/")
    if not sep or not provider_key:
        raise BadRequestError(
            f"Model '{model}' is missing the required 'provider/' prefix.",
            param="model",
            code="invalid_model",
        )
    if not upstream_model:
        raise BadRequestError(
            f"Model '{model}' is missing the upstream model name after the prefix.",
            param="model",
            code="invalid_model",
        )
    if provider_key not in known_providers:
        raise BadRequestError(
            f"Unknown provider '{provider_key}'.",
            param="model",
            code="invalid_model",
        )
    return provider_key, upstream_model


# --------------------------------------------------------------------------- #
# POST /v1/batches — create
# --------------------------------------------------------------------------- #


@router.post("")
async def create_batch(
    body: BatchCreate,
    db: DBSession,
    storage: StorageDep,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> BatchSchema:
    """Create a batch from an uploaded JSONL input file (spec §3 create flow)."""
    now = SystemClock.now()
    body_dict = body.model_dump(mode="json")
    body_hash = _canonical_hash(body_dict)

    # --- idempotency: short-circuit on in-TTL match (spec §6 / AGENTS.md §7) ---
    if idempotency_key is not None:
        existing = await _lookup_idempotency(db, idempotency_key, now)
        if existing is not None:
            idem_row, batch_row = existing
            if idem_row.body_hash != body_hash:
                raise ConflictError(
                    "Idempotency key already in use with a different request body.",
                    code="idempotency_key_conflict",
                    param="idempotency_key",
                )
            return BatchSchema.from_model(batch_row)

    # --- file lookup + boundary validation (spec §3 step 2) ---
    file_row = await db.get(FileObject, body.input_file_id)
    if file_row is None:
        raise NotFoundError(
            f"No such file: {body.input_file_id}",
            param="input_file_id",
            code="not_found",
        )
    if file_row.purpose != "batch":
        raise BadRequestError(
            f"File {body.input_file_id} has purpose '{file_row.purpose}'; must be 'batch'.",
            param="input_file_id",
            code="invalid_purpose",
        )
    # Uploads are atomic in v1 (T6 ``os.replace``), so ``uploaded`` already
    # means "byte-ready". The spec's "is processed" wording (§3) is satisfied
    # because processing is synchronous: there is no async-pending state to
    # wait out. An ``error`` file is the only true reject here.
    if file_row.status == "error":
        raise BadRequestError(
            f"File {body.input_file_id} is in error state and cannot be used.",
            param="input_file_id",
            code="file_error",
        )
    if file_row.status not in ("uploaded", "processed"):
        raise BadRequestError(
            f"File {body.input_file_id} is not ready (status='{file_row.status}').",
            param="input_file_id",
            code="file_not_ready",
        )

    # --- parse + validate each JSONL line (spec §3 step 2) ---
    parsed_lines, line_errors = await _parse_input_lines(
        storage, body.input_file_id, settings.max_lines_per_batch
    )

    if not parsed_lines and not line_errors:
        # An empty file should have been rejected at upload (T6 writes nothing
        # for a zero-byte body), but a hand-edited file row pointing at an empty
        # artefact must still surface 400 here rather than creating a batch
        # with zero lines.
        raise BadRequestError(
            f"Input file {body.input_file_id} contains no batch request lines.",
            param="input_file_id",
            code="empty_file",
        )

    if line_errors:
        # Spec §3 step 2: "fail the whole batch at validation if **any** line
        # is malformed JSON / missing required fields." Persist a batch row in
        # ``failed`` with ``errors.data`` listing offending line numbers; no
        # ``batch_lines`` rows. The idempotency record is still written so a
        # retry with the same key + same body returns this same failed batch.
        batch_row = Batch(
            endpoint=body.endpoint,
            input_file_id=body.input_file_id,
            completion_window=body.completion_window,
            status="failed",
            created_at=now,
            failed_at=now,
            expires_at=now + timedelta(hours=_COMPLETION_WINDOW_HOURS),
            errors=BatchErrors(data=line_errors).model_dump(mode="json"),
            metadata_=body.metadata,
        )
        db.add(batch_row)
        await db.flush()  # populate batch_row.id from the client-side default
        batch_row = await _commit_with_idempotency_claim(
            db,
            batch_row=batch_row,
            idempotency_key=idempotency_key,
            body_hash=body_hash,
            now=now,
        )
        log.info(
            "batches.create.failed_validation",
            batch_id=batch_row.id,
            input_file_id=body.input_file_id,
            line_errors=len(line_errors),
        )
        return BatchSchema.from_model(batch_row)

    # --- all lines parsed cleanly: resolve provider/model per line (spec §7) ---
    # Raises 400 invalid_request_error (param=model) for missing prefix or
    # unknown provider BEFORE any batch row is persisted, so a bad-model line
    # produces a clean reject with no half-batch state to roll back.
    registry = get_registry()
    known_providers = frozenset(registry.names())
    resolved: list[tuple[BatchInputLine, str, str]] = []
    for line in parsed_lines:
        provider_key, upstream_model = _resolve_model_for_line(line, known_providers)
        resolved.append((line, provider_key, upstream_model))

    # --- persist batch (status=validating) + one batch_line per line ---
    batch_row = Batch(
        endpoint=body.endpoint,
        input_file_id=body.input_file_id,
        completion_window=body.completion_window,
        status="validating",
        created_at=now,
        expires_at=now + timedelta(hours=_COMPLETION_WINDOW_HOURS),
        metadata_=body.metadata,
    )
    db.add(batch_row)
    await db.flush()  # populate batch_row.id
    for line_no, (line, provider_key, upstream_model) in enumerate(resolved):
        db.add(
            BatchLine(
                batch_id=batch_row.id,
                line_no=line_no,
                custom_id=line.custom_id,
                method=line.method,
                url=line.url,
                body=line.body,
                provider=provider_key,
                upstream_model=upstream_model,
            )
        )

    batch_row = await _commit_with_idempotency_claim(
        db,
        batch_row=batch_row,
        idempotency_key=idempotency_key,
        body_hash=body_hash,
        now=now,
    )
    log.info(
        "batches.create.validating",
        batch_id=batch_row.id,
        input_file_id=body.input_file_id,
        line_count=len(resolved),
    )
    return BatchSchema.from_model(batch_row)


# --------------------------------------------------------------------------- #
# GET /v1/batches/{batch_id} — retrieve
# --------------------------------------------------------------------------- #


@router.get("/{batch_id}")
async def retrieve_batch(batch_id: str, db: DBSession) -> BatchSchema:
    """Retrieve a single batch by id (spec §3 retrieve; OpenAI-shaped)."""
    row = await db.get(Batch, batch_id)
    if row is None:
        raise NotFoundError(f"No such batch: {batch_id}")
    return BatchSchema.from_model(row)


# --------------------------------------------------------------------------- #
# GET /v1/batches — list
# --------------------------------------------------------------------------- #

# OpenAI Batch list accepts only ``after`` + ``limit`` (no ``order`` param,
# unlike /v1/files). Default 20, max 100.
_DEFAULT_BATCH_LIST_LIMIT = 20
_MAX_BATCH_LIST_LIMIT = 100


@router.get("")
async def list_batches(
    db: DBSession,
    after: str | None = Query(None),
    limit: int = Query(_DEFAULT_BATCH_LIST_LIMIT, ge=1, le=_MAX_BATCH_LIST_LIMIT),
) -> BatchList:
    """Cursor-paginated batch list, newest-first (spec §3 list; OpenAI-shaped).

    Ordered by ``created_at`` desc with an ``id`` tiebreak so equal-timestamp
    rows paginate stably. The cursor is the prior page's ``last_id``; the
    query fetches ``limit + 1`` rows to decide ``has_more``.
    """
    stmt = select(Batch).order_by(Batch.created_at.desc(), Batch.id.desc()).limit(limit + 1)
    if after is not None:
        cursor_subq = select(Batch.created_at).where(Batch.id == after).scalar_subquery()
        # desc ordering: next page = rows strictly older than the cursor row
        # (tiebreak on id).
        stmt = stmt.where(
            (Batch.created_at < cursor_subq)
            | ((Batch.created_at == cursor_subq) & (Batch.id < after))
        )

    result = await db.execute(stmt)
    rows = list(result.scalars().all())
    has_more = len(rows) > limit
    page = rows[:limit]
    return BatchList(
        data=[BatchSchema.from_model(b) for b in page],
        first_id=page[0].id if page else None,
        last_id=page[-1].id if page else None,
        has_more=has_more,
    )


# --------------------------------------------------------------------------- #
# POST /v1/batches/{batch_id}/cancel
# --------------------------------------------------------------------------- #


@router.post("/{batch_id}/cancel")
async def cancel_batch(batch_id: str, db: DBSession) -> BatchSchema:
    """Cancel an in-progress batch (spec §3 cancel; OpenAI-shaped).

    Only ``in_progress`` batches are cancelable; any other status surfaces as
    409 ``Cannot cancel a batch with status '<status>'.`` (matching the OpenAI
    envelope). On success the batch moves ``in_progress → cancelling →
    cancelled`` synchronously, ``paused_until`` is cleared (cancel-during-paused
    is allowed, spec §6), and remaining ``pending`` lines flip to ``cancelled``.

    ``in_progress`` lines (claimed by a running dispatcher) are left untouched
    here — the dispatcher (T12) checks the cancellation flag between lines and
    finalizes its own claimed line. The status guard is atomic: if another
    caller moved the state between the pre-check and the guarded ``UPDATE``,
    the transition returns 0 rows and we refresh to report the true status.
    """
    batch = await db.get(Batch, batch_id)
    if batch is None:
        raise NotFoundError(f"No such batch: {batch_id}")

    if batch.status != "in_progress":
        raise ConflictError(f"Cannot cancel a batch with status '{batch.status}'.")

    now = SystemClock.now()
    ok = await batch_to_cancelling(db, batch_id, now=now)
    if not ok:
        # Lost a race between the pre-check and the guarded transition; report
        # the current status the same way as a non-cancelable attempt.
        await db.refresh(batch)
        raise ConflictError(f"Cannot cancel a batch with status '{batch.status}'.")

    # Cancel-during-paused: clear the pause so the scheduler/dispatcher doesn't
    # keep skipping this batch (spec §6).
    await clear_paused(db, batch_id)
    # Flip remaining pending lines; in_progress lines finish on their own (T12).
    await cancel_remaining_pending(db, batch_id)
    await batch_to_cancelled(db, batch_id, now=now)
    await db.refresh(batch)
    log.info("batches.cancelled", batch_id=batch_id)
    return BatchSchema.from_model(batch)


__all__ = ["router"]
