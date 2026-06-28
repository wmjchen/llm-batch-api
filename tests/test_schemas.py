"""Schemas serialize byte-compatible OpenAI Batch / File / BatchInputLine objects.

Two kinds of assertions:
  * the field SET and on-the-wire shape matches the spec / docs (keys, types,
    Unix timestamps, internal-only columns excluded).
  * the official ``openai`` SDK round-trips each emitted dict without coercion
    (US-1 proof at the serialization layer).
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from openai.types.batch import Batch as SdkBatch
from openai.types.batch_error import BatchError as SdkBatchError
from openai.types.file_object import FileObject as SdkFileObject

from batch_llm_api.models import Batch as BatchORM
from batch_llm_api.models import FileObject as FileObjectORM
from batch_llm_api.schemas import Batch, BatchInputLine, BatchRequestCounts, FileObject

EPOCH = datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC)


def _batch_orm(**overrides: object) -> BatchORM:
    base: dict[str, object] = {
        "id": "batch_abc",
        "endpoint": "/v1/chat/completions",
        "input_file_id": "file-abc",
        "completion_window": "24h",
        "status": "completed",
        "created_at": EPOCH,
        "request_counts_total": 10,
        "request_counts_completed": 8,
        "request_counts_failed": 2,
    }
    base.update(overrides)
    return BatchORM(**base)  # type: ignore[arg-type]


def _file_orm(**overrides: object) -> FileObjectORM:
    base: dict[str, object] = {
        "id": "file-abc",
        "bytes": 120000,
        "created_at": EPOCH,
        "filename": "training_data.jsonl",
        "purpose": "batch",
        "status": "processed",
        "content_path": "/storage/input/file-abc.jsonl",
    }
    base.update(overrides)
    return FileObjectORM(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------


def test_batch_from_model_emits_documented_keys_only() -> None:
    orm = _batch_orm(
        output_file_id="file-out",
        error_file_id="file-err",
        in_progress_at=EPOCH,
        expires_at=EPOCH,
        finalizing_at=EPOCH,
        completed_at=EPOCH,
        errors={
            "object": "list",
            "data": [{"code": "invalid", "line": 3, "message": "bad", "param": "body"}],
        },
    )
    obj = Batch.from_model(orm)
    dumped = obj.model_dump()

    expected_keys = {
        "id",
        "object",
        "endpoint",
        "input_file_id",
        "completion_window",
        "status",
        "output_file_id",
        "error_file_id",
        "created_at",
        "in_progress_at",
        "expires_at",
        "finalizing_at",
        "completed_at",
        "failed_at",
        "expired_at",
        "cancelling_at",
        "cancelled_at",
        "request_counts",
        "errors",
        "metadata",
    }
    assert set(dumped.keys()) == expected_keys
    # Internal-only columns must never leak (spec §3 pause/idempotency are internal).
    assert "paused_until" not in dumped
    assert "idempotency_key" not in dumped


def test_batch_timestamps_are_unix_seconds() -> None:
    obj = Batch.from_model(_batch_orm(in_progress_at=EPOCH))
    assert obj.created_at == int(EPOCH.timestamp())
    assert obj.in_progress_at == int(EPOCH.timestamp())
    assert obj.failed_at is None


def test_batch_request_counts_shape() -> None:
    obj = Batch.from_model(_batch_orm())
    assert obj.request_counts.model_dump() == {"total": 10, "completed": 8, "failed": 2}


def test_batch_errors_envelope_is_list_shaped() -> None:
    obj = Batch.from_model(
        _batch_orm(errors={"object": "list", "data": [{"code": "invalid", "line": 3}]})
    )
    assert obj.errors is not None
    assert obj.errors.object == "list"
    assert obj.errors.data[0].code == "invalid"
    assert obj.errors.data[0].line == 3


def test_batch_metadata_passthrough() -> None:
    obj = Batch.from_model(_batch_orm())
    assert obj.metadata is None
    orm = _batch_orm()
    orm.metadata_ = {"foo": "bar"}
    assert Batch.from_model(orm).metadata == {"foo": "bar"}


def test_batch_parses_with_openai_sdk() -> None:
    obj = Batch.from_model(
        _batch_orm(
            output_file_id="file-out",
            in_progress_at=EPOCH,
            completed_at=EPOCH,
            errors={
                "object": "list",
                "data": [{"code": "invalid", "line": 3, "message": "bad", "param": "body"}],
            },
            metadata_={"foo": "bar"},
        )
    )
    parsed = SdkBatch.model_validate(obj.model_dump())
    assert parsed.id == "batch_abc"
    assert parsed.object == "batch"
    assert parsed.request_counts is not None
    assert parsed.request_counts.total == 10
    assert parsed.errors is not None
    assert SdkBatchError.model_validate(parsed.errors.data[0].model_dump()).code == "invalid"
    assert parsed.metadata == {"foo": "bar"}


# ---------------------------------------------------------------------------


def test_file_object_keys_and_timestamps() -> None:
    obj = FileObject.from_model(_file_orm())
    dumped = obj.model_dump()
    assert set(dumped.keys()) == {
        "id",
        "object",
        "bytes",
        "created_at",
        "filename",
        "purpose",
        "status",
        "expires_at",
        "status_details",
    }
    assert dumped["object"] == "file"
    assert dumped["created_at"] == int(EPOCH.timestamp())
    # v1 never populates expires_at; it serializes as None so the SDK
    # round-trips the optional without coercion.
    assert dumped["expires_at"] is None
    # content_path is internal-only and never serialized.
    assert "content_path" not in dumped


def test_file_object_password_purpose_folded_to_batch_output() -> None:
    """batch_error stored internally but emitted as batch_output (SDK-valid)."""
    obj = FileObject.from_model(_file_orm(purpose="batch_error"))
    assert obj.purpose == "batch_output"


def test_file_object_parses_with_openai_sdk() -> None:
    obj = FileObject.from_model(_file_orm(purpose="batch_error"))
    parsed = SdkFileObject.model_validate(obj.model_dump())
    assert parsed.id == "file-abc"
    assert parsed.purpose == "batch_output"


# ---------------------------------------------------------------------------


def test_batch_input_line_required_fields() -> None:
    line = BatchInputLine.model_validate(
        {
            "custom_id": "req-1",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": "openai/gpt-4o-mini",
                "messages": [{"role": "user", "content": "hi"}],
            },
        }
    )
    assert line.custom_id == "req-1"
    assert line.body["model"] == "openai/gpt-4o-mini"


@pytest.mark.parametrize(
    "payload, missing",
    [
        ({"method": "POST", "url": "/v1/chat/completions", "body": {}}, "custom_id"),
        ({"custom_id": "x", "url": "/v1/chat/completions", "body": {}}, "method"),
        ({"custom_id": "x", "method": "POST", "body": {}}, "url"),
        ({"custom_id": "x", "method": "POST", "url": "/v1/chat/completions"}, "body"),
    ],
)
def test_batch_input_line_rejects_missing_required_fields(
    payload: dict[str, object], missing: str
) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as excinfo:
        BatchInputLine.model_validate(payload)
    assert missing in str(excinfo.value)


def test_batch_request_counts_requires_all_three() -> None:
    assert BatchRequestCounts().model_dump() == {"total": 0, "completed": 0, "failed": 0}
