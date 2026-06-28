"""Round-trip the ORM against the real Postgres test schema (spec §4 / plan T2).

Covers each table's required columns, server defaults (object discriminator,
created_at, status defaults), JSONB round-trip, and the idempotency_key unique
constraint. Later slices depend on this exact layout.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from batch_llm_api.models import Batch, BatchLine, FileObject, Idempotency

pytestmark = pytest.mark.asyncio


async def test_batch_defaults_and_jsonb_round_trip(session) -> None:  # type: ignore[no-untyped-def]
    batch = Batch(endpoint="/v1/chat/completions", input_file_id="file_abc")
    session.add(batch)
    await session.commit()

    fetched = (await session.execute(select(Batch).where(Batch.id == batch.id))).scalar_one()

    assert fetched.object == "batch"
    assert fetched.status == "validating"
    assert fetched.completion_window == "24h"
    assert fetched.request_counts_total == 0
    assert isinstance(fetched.created_at, datetime)
    assert fetched.errors is None
    assert fetched.metadata_ is None

    fetched.errors = {"data": [{"code": "invalid_request_error", "line": 3}]}
    fetched.metadata_ = {"customer": "acme"}
    await session.commit()

    again = await session.get(Batch, batch.id)
    assert again is not None
    assert again.errors == {"data": [{"code": "invalid_request_error", "line": 3}]}
    assert again.metadata_ == {"customer": "acme"}


async def test_file_object_defaults(session) -> None:  # type: ignore[no-untyped-def]
    f = FileObject(
        bytes=42, filename="in.jsonl", purpose="batch", content_path="/storage/input/in.jsonl"
    )
    session.add(f)
    await session.commit()

    fetched = await session.get(FileObject, f.id)
    assert fetched is not None
    assert fetched.object == "file"
    assert fetched.status == "uploaded"
    assert fetched.bytes == 42
    assert fetched.purpose == "batch"
    assert isinstance(fetched.created_at, datetime)


async def test_batch_line_defaults_and_jsonb(session) -> None:  # type: ignore[no-untyped-def]
    batch = Batch(endpoint="/v1/chat/completions", input_file_id="file_abc")
    session.add(batch)
    await session.flush()

    line = BatchLine(
        batch_id=batch.id,
        line_no=1,
        custom_id="req-1",
        method="POST",
        url="/v1/chat/completions",
        body={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        provider="openai",
        upstream_model="gpt-4o-mini",
    )
    session.add(line)
    await session.commit()

    fetched = await session.get(BatchLine, line.id)
    assert fetched is not None
    assert fetched.status == "pending"
    assert fetched.response is None
    assert fetched.error is None
    assert fetched.body["model"] == "openai/gpt-4o-mini"
    assert isinstance(fetched.updated_at, datetime)

    fetched.response = {"id": "chatcmpl-x"}
    fetched.error = {"code": "rate_limit_exceeded"}
    await session.commit()
    again = await session.get(BatchLine, line.id)
    assert again is not None
    assert again.response == {"id": "chatcmpl-x"}
    assert again.error == {"code": "rate_limit_exceeded"}


async def test_idempotency_round_trip(session) -> None:  # type: ignore[no-untyped-def]
    batch = Batch(endpoint="/v1/chat/completions", input_file_id="file_abc")
    session.add(batch)
    await session.flush()

    row = Idempotency(
        key="req-key-1",
        batch_id=batch.id,
        body_hash="a" * 64,
        expires_at=datetime.now(tz=UTC) + timedelta(hours=24),
    )
    session.add(row)
    await session.commit()

    fetched = await session.get(Idempotency, "req-key-1")
    assert fetched is not None
    assert fetched.body_hash == "a" * 64
    assert fetched.batch_id == batch.id


async def test_batch_idempotency_key_unique(session) -> None:  # type: ignore[no-untyped-def]
    a = Batch(
        endpoint="/v1/chat/completions",
        input_file_id="file_a",
        idempotency_key="dup-key",
    )
    b = Batch(
        endpoint="/v1/chat/completions",
        input_file_id="file_b",
        idempotency_key="dup-key",
    )
    session.add_all([a, b])
    with pytest.raises(IntegrityError):
        await session.commit()
