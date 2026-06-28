"""OpenAI-shaped pydantic v2 schemas (response/view layer).

These models are the **wire shape** server code emits; they are byte-compatible
with the official ``openai`` SDK so a drop-in client (US-1) round-trips them
without coercion. They are deliberately separate from ``models.py`` (the ORM):
the ORM mirrors spec §4 exactly including internal-only columns
(``paused_until``, ``idempotency_key``, ``content_path``) that must never reach
the wire, and one internal-only file purpose (``batch_error``) that the SDK's
``FileObject.purpose`` literal rejects — so ``FileObject.from_model`` folds it
onto the SDK-valid ``batch_output`` value before serialization.

Timestamps become Unix seconds (OpenAI convention) rather than ISO datimes.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from batch_llm_api.models import Batch as BatchORM
from batch_llm_api.models import FileObject as FileObjectORM


def _unix(dt: datetime | None) -> int | None:
    """Convert an optional tz-aware datetime to Unix seconds (OpenAI convention)."""
    return int(dt.timestamp()) if dt is not None else None


class BatchErrorItem(BaseModel):
    """One entry inside ``Batch.errors.data`` (matches ``openai.types.batch_error.BatchError``)."""

    model_config = ConfigDict(extra="allow")
    code: str | None = None
    line: int | None = None
    message: str | None = None
    param: str | None = None


class BatchErrors(BaseModel):
    """The ``errors`` envelope on a Batch object (``{object: "list", data: [...]}``)."""

    model_config = ConfigDict(extra="allow")
    object: str = "list"
    data: list[BatchErrorItem] = Field(default_factory=list)


class BatchRequestCounts(BaseModel):
    """``request_counts`` sub-object — all three fields required by the SDK type."""

    model_config = ConfigDict(extra="allow")
    total: int = 0
    completed: int = 0
    failed: int = 0


class Batch(BaseModel):
    """OpenAI ``Batch`` object — field-for-field with ``openai.types.batch.Batch``.

    Internal-only columns (``paused_until``, ``idempotency_key``) are NOT surfaced
    here; spec §3 calls the pause state "internal" / "caller-visible status stays
    in_progress". SDK-only optional fields ``model`` and ``usage`` are omitted
    (the SDK accepts absent optionals) since the data model does not track them.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    object: Literal["batch"] = "batch"
    endpoint: str
    input_file_id: str
    completion_window: str
    status: Literal[
        "validating",
        "failed",
        "in_progress",
        "finalizing",
        "completed",
        "expired",
        "cancelling",
        "cancelled",
    ]
    output_file_id: str | None = None
    error_file_id: str | None = None
    created_at: int
    in_progress_at: int | None = None
    expires_at: int | None = None
    finalizing_at: int | None = None
    completed_at: int | None = None
    failed_at: int | None = None
    expired_at: int | None = None
    cancelling_at: int | None = None
    cancelled_at: int | None = None
    request_counts: BatchRequestCounts = Field(default_factory=BatchRequestCounts)
    errors: BatchErrors | None = None
    metadata: dict[str, Any] | None = None

    @classmethod
    def from_model(cls, b: BatchORM) -> Batch:
        """Project an ORM ``Batch`` row into the wire shape.

        ``object`` is hard-coded: the column default is ``"batch"`` and ``b.object``
        is the storage-time discriminator, never caller-controlled. Internal-only
        paused/idempotency bookkeeping is dropped here (spec §3).
        """
        return cls(
            id=b.id,
            object="batch",
            endpoint=b.endpoint,
            input_file_id=b.input_file_id,
            completion_window=b.completion_window,
            status=b.status,
            output_file_id=b.output_file_id,
            error_file_id=b.error_file_id,
            created_at=int(b.created_at.timestamp()),
            in_progress_at=_unix(b.in_progress_at),
            expires_at=_unix(b.expires_at),
            finalizing_at=_unix(b.finalizing_at),
            completed_at=_unix(b.completed_at),
            failed_at=_unix(b.failed_at),
            expired_at=_unix(b.expired_at),
            cancelling_at=_unix(b.cancelling_at),
            cancelled_at=_unix(b.cancelled_at),
            request_counts=BatchRequestCounts(
                total=b.request_counts_total,
                completed=b.request_counts_completed,
                failed=b.request_counts_failed,
            ),
            errors=BatchErrors.model_validate(b.errors) if b.errors is not None else None,
            metadata=b.metadata_,
        )


class FileObject(BaseModel):
    """OpenAI ``File`` object — field-for-field with ``openai.types.file_object.FileObject``.

    ``content_path`` is internal and never serialized. The spec stores the per-batch
    error JSONL with ``purpose='batch_error'``, but the SDK's ``FileObject.purpose``
    literal does not admit ``batch_error`` — so it is emitted as the SDK-valid
    ``batch_output`` here (storage keeps ``batch_error`` for internal/admin queries).
    ``expires_at`` is part of the SDK type; v1 never populates it (the column is
    nullable) but the wire shape accepts the optional so round-trips don't coerce.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    object: Literal["file"] = "file"
    bytes: int
    created_at: int
    filename: str
    purpose: str
    status: Literal["uploaded", "processed", "error"]
    expires_at: int | None = None
    status_details: str | None = None

    @classmethod
    def from_model(cls, f: FileObjectORM) -> FileObject:
        emitted_purpose = "batch_output" if f.purpose == "batch_error" else f.purpose
        return cls(
            id=f.id,
            object="file",
            bytes=f.bytes,
            created_at=int(f.created_at.timestamp()),
            filename=f.filename,
            purpose=emitted_purpose,
            status=f.status,
            expires_at=_unix(f.expires_at),
        )


class FileDeleted(BaseModel):
    """OpenAI ``FileDeleted`` envelope returned by ``DELETE /files/{id}``.

    Matches ``openai.types.FileDeleted``: ``{id, object: "file", deleted: true}``.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    object: Literal["file"] = "file"
    deleted: bool = True


class FileList(BaseModel):
    """OpenAI cursor-paginated list envelope for ``GET /files``.

    ``object: "list"``, ``data`` rows, ``first_id``/``last_id`` are the bounding
    page cursors (object IDs), ``has_more`` advises the caller whether to issue
    another request with ``after=last_id``.
    """

    model_config = ConfigDict(extra="ignore")

    object: Literal["list"] = "list"
    data: list[FileObject] = Field(default_factory=list)
    first_id: str | None = None
    last_id: str | None = None
    has_more: bool = False


class BatchInputLine(BaseModel):
    """One line of an uploaded batch input JSONL (spec §3 create flow).

    Used by the create-validation path (T10) to parse each line; all four fields
    are required and a missing/malformed one fails the whole batch at validation.
    """

    model_config = ConfigDict(extra="forbid")

    custom_id: str
    method: str
    url: str
    body: dict[str, Any]


class BatchCreate(BaseModel):
    """Request body for ``POST /v1/batches`` — mirrors ``openai.types.batch_create_params``.

    Spec §7 restricts v1 upstreams to ``/v1/chat/completions`` and ``/v1/embeddings``;
    the wider OpenAI enum is rejected at the boundary via ``Literal`` so a stock
    client targeting an unsupported endpoint gets the same 422 shape FastAPI emits
    for any schema-violating body. ``completion_window`` is locked to ``"24h"``
    (spec §6: only ``24h`` is accepted, reject others at create).

    The ``Idempotency-Key`` extension (spec §1) is a request **header**, not a
    body field, so the route reads it via ``Header()`` — it never appears in
    ``model_dump()`` and therefore never enters the body-hash digest.
    """

    model_config = ConfigDict(extra="forbid")

    input_file_id: str
    endpoint: Literal["/v1/chat/completions", "/v1/embeddings"]
    completion_window: Literal["24h"]
    metadata: dict[str, str] | None = None


class BatchList(BaseModel):
    """OpenAI cursor-paginated list envelope for ``GET /v1/batches``.

    Mirrors ``FileList``: ``object: "list"``, ``data`` rows, ``first_id``/
    ``last_id`` bound the page (object IDs), ``has_more`` advises the caller
    whether to issue another request with ``after=last_id``.

    The official ``openai`` SDK's ``SyncCursorPage[Batch]`` only declares
    ``data`` + ``has_more`` and silently discards ``object``/``first_id``/
    ``last_id``, but the wire HTTP API emits all five for byte-compatibility
    with raw HTTP and non-Python clients.
    """

    model_config = ConfigDict(extra="ignore")

    object: Literal["list"] = "list"
    data: list[Batch] = Field(default_factory=list)
    first_id: str | None = None
    last_id: str | None = None
    has_more: bool = False
