"""Files API — ``/v1/files`` (spec §1, §3; plan T7).

Implements the five OpenAI-shaped endpoints backed by the ``files`` table (T2)
and the async FS layer (T6):

  POST   /v1/files            multipart upload (file + purpose); 413 on overrun,
                              400 for an invalid ``purpose`` (incl. ``fine-tune``),
                              returns an OpenAI ``FileObject``.
  GET    /v1/files            cursor-paginated list keyed by ``id``; supports
                              ``after`` / ``limit`` / ``order`` / ``purpose`` per
                              the OpenAI reference, ordered by ``created_at``.
  GET    /v1/files/{id}       retrieve metadata; 404 if missing.
  GET    /v1/files/{id}/content  stream the raw JSONL bytes (``Accept: application/binary``).
  DELETE /v1/files/{id}       OpenAI ``FileDeleted`` envelope; refused with 409
                              ``file_in_use`` while referenced by a non-terminal batch.

Byte-compatibility with the official ``openai`` SDK is hard: every response
serializes via ``schemas.FileObject.from_model`` (which folds ``batch_error`` →
``batch_output`` and emits Unix-second timestamps). The list/delete envelopes
match ``openai.types.FileDeleted`` / the ``{object:"list", data, first_id,
last_id, has_more}`` cursor page.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from batch_llm_api.auth import require_api_key
from batch_llm_api.db import get_db_session
from batch_llm_api.errors import BadRequestError, ConflictError, NotFoundError
from batch_llm_api.models import Batch, FileObject, _gen_id
from batch_llm_api.schemas import FileDeleted, FileList
from batch_llm_api.schemas import FileObject as FileObjectSchema
from batch_llm_api.storage import Storage, get_storage, kind_for_purpose

router = APIRouter(prefix="/v1/files", tags=["files"], dependencies=[Depends(require_api_key)])

# Annotated aliases keep call sites readable and dodge ruff B008 (no calls in defaults).
UploadPart = Annotated[UploadFile, File(description="The JSONL file to upload.")]
PurposeForm = Annotated[str, Form()]
DBSession = Annotated[AsyncSession, Depends(get_db_session)]
StorageDep = Annotated[Storage, Depends(get_storage)]

# Accepted upload purposes (spec §4 / spec §7). ``fine-tune`` is in the OpenAI
# literal set but spec §7 rejects it as a v1 non-goal — surface it as
# ``invalid_request_error`` with ``param=purpose`` so a stock client gets the
# expected shape.
_ALLOWED_PURPOSES: frozenset[str] = frozenset({"batch", "batch_output", "batch_error"})

# Bounded by the OpenAI list reference: 1..10_000, default 10_000.
_MAX_LIST_LIMIT = 10_000
_DEFAULT_LIST_LIMIT = 10_000

# Terminal batch statuses after which the input file is no longer "in use".
# Anything outside this set on a referencing batch row blocks delete (spec §6).
_TERMINAL_BATCH_STATUSES: frozenset[str] = frozenset(
    {"completed", "failed", "expired", "cancelled"}
)


async def _stream_upload(upload: UploadFile) -> AsyncIterator[bytes]:
    """Yield ``UploadFile`` bytes chunk-by-chunk so storage can cap mid-stream.

    ``await upload_file.read()`` would buffer the whole body, defeating the
    streaming ``MAX_FILE_SIZE_MB`` guard in T6; ``chunks()`` iterates the
    Starlette ``UploadFile`` piecewise.
    """
    while True:
        chunk = await upload.read(64 * 1024)
        if not chunk:
            return
        yield chunk


# --------------------------------------------------------------------------- #
# POST /v1/files
# --------------------------------------------------------------------------- #


@router.post("")
async def upload_file(
    file: UploadPart,
    purpose: PurposeForm,
    db: DBSession,
    storage: StorageDep,
) -> FileObjectSchema:
    if purpose not in _ALLOWED_PURPOSES:
        raise BadRequestError(
            f"Unsupported purpose: {purpose!r}. Allowed: batch, batch_output, batch_error.",
            param="purpose",
            code="invalid_purpose",
        )

    # A multipart upload with no ``file`` part gives Starlette an empty UploadFile;
    # reject it explicitly so we don't write an empty JSONL or insert a zero-byte row.
    if file.filename is None or file.filename == "":
        raise BadRequestError("Missing 'file' part in multipart body.", param="file")

    # Generate the id up front so storage and the DB row share it. The ORM
    # default would mint a fresh id on flush, but T6 persists by file_id, so
    # we set it ourselves to keep both keys consistent.
    file_id = _gen_id("file")
    filename = file.filename
    final_path = storage.final_path(file_id, kind_for_purpose(purpose))

    nbytes, _nlines = await storage.write_input_stream(file_id, _stream_upload(file))

    row = FileObject(
        id=file_id,
        bytes=nbytes,
        filename=filename,
        purpose=purpose,
        status="uploaded",
        content_path=str(final_path),
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return FileObjectSchema.from_model(row)


# --------------------------------------------------------------------------- #
# GET /v1/files
# --------------------------------------------------------------------------- #


@router.get("")
async def list_files(
    db: DBSession,
    purpose: str | None = Query(None),
    after: str | None = Query(None),
    limit: int = Query(_DEFAULT_LIST_LIMIT, ge=1, le=_MAX_LIST_LIMIT),
    order: str = Query("desc"),
) -> FileList:
    # Sort by created_at (the documented OpenAI ordering column) — id ties break
    # deterministically by ASCII so pagination is stable across equal timestamps.
    if order.lower() == "asc":
        order_col = FileObject.created_at.asc()
        id_tiebreak = FileObject.id.asc()
    else:
        order_col = FileObject.created_at.desc()
        id_tiebreak = FileObject.id.desc()

    stmt = select(FileObject).order_by(order_col, id_tiebreak).limit(limit + 1)

    if purpose is not None:
        # Match against the raw stored purpose (spec stores ``batch_error``; the
        # wire folds it to ``batch_output`` at the FileObject level, so callers
        # asking for ``batch_output`` get both purposes via a coalesce).
        if purpose == "batch_output":
            stmt = stmt.where(FileObject.purpose.in_(["batch_output", "batch_error"]))
        else:
            stmt = stmt.where(FileObject.purpose == purpose)

    if after is not None:
        # Cursor by id: fetch the cursor row's created_at, then filter rows
        # ordering after that point. Use a correlated subquery so the same
        # statement works regardless of asc/desc choice.
        cursor_subq = select(FileObject.created_at).where(FileObject.id == after).scalar_subquery()
        if order.lower() == "asc":
            stmt = stmt.where(
                (FileObject.created_at > cursor_subq)
                | ((FileObject.created_at == cursor_subq) & (FileObject.id > after))
            )
        else:
            stmt = stmt.where(
                (FileObject.created_at < cursor_subq)
                | ((FileObject.created_at == cursor_subq) & (FileObject.id < after))
            )

    result = await db.execute(stmt)
    rows = list(result.scalars().all())
    has_more = len(rows) > limit
    page = rows[:limit]
    first_id = page[0].id if page else None
    last_id = page[-1].id if page else None

    return FileList(
        data=[FileObjectSchema.from_model(f) for f in page],
        first_id=first_id,
        last_id=last_id,
        has_more=has_more,
    )


# --------------------------------------------------------------------------- #
# GET /v1/files/{file_id}
# --------------------------------------------------------------------------- #


@router.get("/{file_id}")
async def retrieve_file(
    file_id: str,
    db: DBSession,
) -> FileObjectSchema:
    row = await db.get(FileObject, file_id)
    if row is None:
        raise NotFoundError(f"No such file: {file_id}")
    return FileObjectSchema.from_model(row)


# --------------------------------------------------------------------------- #
# GET /v1/files/{file_id}/content
# --------------------------------------------------------------------------- #


@router.get("/{file_id}/content")
async def file_content(
    file_id: str,
    db: DBSession,
    storage: StorageDep,
) -> StreamingResponse:
    row = await db.get(FileObject, file_id)
    if row is None:
        raise NotFoundError(f"No such file: {file_id}")
    kind = kind_for_purpose(row.purpose)

    async def body() -> AsyncIterator[bytes]:
        async for chunk in storage.read_bytes(file_id, kind):
            yield chunk

    # OpenAI SDK sets ``Accept: application/binary``; mirror that as the
    # Content-Type so a download doesn't get re-interpreted as JSON/text.
    return StreamingResponse(
        body(),
        media_type="application/binary",
        headers={
            "Content-Disposition": f'attachment; filename="{row.filename}"',
        },
    )


# --------------------------------------------------------------------------- #
# DELETE /v1/files/{file_id}
# --------------------------------------------------------------------------- #


@router.delete("/{file_id}")
async def delete_file(
    file_id: str,
    db: DBSession,
    storage: StorageDep,
) -> FileDeleted:
    row = await db.get(FileObject, file_id)
    if row is None:
        raise NotFoundError(f"No such file: {file_id}")

    # Spec §6 / spec §7: file deletion refused while referenced by a non-terminal
    # batch (OpenAI parity). We only inspect ``input_file_id`` — output/error
    # file_ids are written by the dispatcher in T13 as the batch enters a terminal
    # transition, so guarding on input references is sufficient at v1.
    referencing = await db.execute(
        select(Batch.id)
        .where(Batch.input_file_id == file_id)
        .where(~Batch.status.in_(_TERMINAL_BATCH_STATUSES))
        .limit(1)
    )
    if referencing.first() is not None:
        raise ConflictError(
            f"File {file_id} is in use by a non-terminal batch and cannot be deleted.",
            code="file_in_use",
        )

    kind = kind_for_purpose(row.purpose)
    await storage.delete(file_id, kind)
    await db.delete(row)
    await db.commit()
    return FileDeleted(id=file_id)
