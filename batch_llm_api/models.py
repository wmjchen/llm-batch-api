"""SQLAlchemy ORM for the four spec §4 tables.

Field names, types, defaults and nullability mirror spec §4 verbatim —
downstream slices (state machine, schemas, dispatch) assume this layout
exactly. ``ids`` are string PKs with prefixed server-side defaults so the
service generates OpenAI-shaped ids (``batch_…``, ``file_…``) without a DB
sequence.

JSONB columns are typed via the Postgres dialect so migrations emit real
``JSONB`` (not ``JSON``), and migrations run identically against the test DB.
"""

from __future__ import annotations

import secrets
from datetime import datetime
from typing import Any

from sqlalchemy import (
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
)


def _gen_id(prefix: str) -> str:
    """Generate an OpenAI-shaped prefixed id (``batch_…`` / ``file_…``)."""
    return f"{prefix}_{secrets.token_hex(12)}"


class Base(DeclarativeBase):
    """Declarative base for all ORM models in the service."""


class Batch(Base):
    __tablename__ = "batches"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: _gen_id("batch"))
    # OpenAI object discriminator; always "batch" for this table.
    object: Mapped[str] = mapped_column(String(16), default="batch")
    endpoint: Mapped[str] = mapped_column(String(128))
    input_file_id: Mapped[str] = mapped_column(String(64))
    completion_window: Mapped[str] = mapped_column(String(8), default="24h")
    status: Mapped[str] = mapped_column(String(24), default="validating")
    output_file_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_file_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    in_progress_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finalizing_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    failed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    cancelling_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    cancelled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    request_counts_total: Mapped[int] = mapped_column(Integer, default=0)
    request_counts_completed: Mapped[int] = mapped_column(Integer, default=0)
    request_counts_failed: Mapped[int] = mapped_column(Integer, default=0)

    errors: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    metadata_: Mapped[dict[str, Any] | None] = mapped_column("metadata", JSONB, nullable=True)

    # Internal pause bookkeeping; not surfaced to callers (spec §3 pause/resume).
    paused_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Documented custom idempotency-key extension; NULL = none provided.
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True, unique=True)

    lines: Mapped[list[BatchLine]] = relationship(
        back_populates="batch", cascade="all, delete-orphan"
    )


class FileObject(Base):
    __tablename__ = "files"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: _gen_id("file"))
    object: Mapped[str] = mapped_column(String(16), default="file")
    bytes: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    filename: Mapped[str] = mapped_column(String(255))
    # batch | batch_output | batch_error; fine-tune is rejected at the boundary.
    purpose: Mapped[str] = mapped_column(String(32))
    # uploaded | processed | error
    status: Mapped[str] = mapped_column(String(16), default="uploaded")
    # Absolute path under STORAGE_DIR; set on upload.
    content_path: Mapped[str] = mapped_column(String(1024))
    # OpenAI FileObject.expires_at; nullable because v1 never populates it but
    # the wire shape must accept the optional so the SDK round-trips it.
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class BatchLine(Base):
    __tablename__ = "batch_lines"

    # ``batch_req_`` prefix matches the OpenAI output/error JSONL ``id`` field
    # so the row id doubles as the line's wire id at finalize time (T13).
    id: Mapped[str] = mapped_column(
        String(64), primary_key=True, default=lambda: _gen_id("batch_req")
    )
    batch_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("batches.id", ondelete="CASCADE"), nullable=False
    )
    line_no: Mapped[int] = mapped_column(Integer)
    custom_id: Mapped[str] = mapped_column(String(512))
    method: Mapped[str] = mapped_column(String(16))
    url: Mapped[str] = mapped_column(String(255))
    body: Mapped[dict[str, Any]] = mapped_column(JSONB)
    # Resolved provider key + upstream model name (the ``/``-prefix split, spec §3).
    provider: Mapped[str] = mapped_column(String(64))
    upstream_model: Mapped[str] = mapped_column(String(128))
    # pending | in_progress | completed | failed | cancelled
    status: Mapped[str] = mapped_column(String(16), default="pending")
    response: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    error: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    batch: Mapped[Batch] = relationship(back_populates="lines")


class Idempotency(Base):
    __tablename__ = "idempotency"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    batch_id: Mapped[str] = mapped_column(String(64), ForeignKey("batches.id"))
    # SHA-256 hex (64 chars) of canonical JSON over the full create body.
    body_hash: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


# Indexes required by spec §4 / plan T2.
Index("ix_batch_lines_batch_id_status", BatchLine.batch_id, BatchLine.status)
Index("ix_batches_status_paused_until", Batch.status, Batch.paused_until)
Index("ix_files_purpose_status", FileObject.purpose, FileObject.status)
Index("ix_idempotency_expires_at", Idempotency.expires_at)
