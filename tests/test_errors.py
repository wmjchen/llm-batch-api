"""Exception → OpenAI-shape response mapping (errors.py).

Each domain error class pins the documented HTTP status and the
``{message,type,param,code}`` envelope shape. The FastAPI handler registered in
``main.py`` just delegates to ``to_response()``; here we assert that contract
directly and via the live handler through ``TestClient``.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from batch_llm_api.errors import (
    AuthenticationError,
    BadRequestError,
    BatchAPIError,
    ConflictError,
    InternalServerError,
    NotFoundError,
    PayloadTooLargeError,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)

CASES: list[tuple[type[BatchAPIError], int, str]] = [
    (BadRequestError, 400, "invalid_request_error"),
    (AuthenticationError, 401, "invalid_request_error"),
    (PermissionDeniedError, 403, "invalid_request_error"),
    (NotFoundError, 404, "invalid_request_error"),
    (ConflictError, 409, "invalid_request_error"),
    (PayloadTooLargeError, 413, "invalid_request_error"),
    (UnprocessableEntityError, 422, "invalid_request_error"),
    (RateLimitError, 429, "rate_limit_error"),
    (InternalServerError, 500, "api_error"),
]


@pytest.mark.parametrize("cls,status,type_", CASES)
def test_each_error_class_pins_status_and_type(
    cls: type[BatchAPIError], status: int, type_: str
) -> None:
    exc = cls()
    body = exc.to_response()
    assert exc.status_code == status
    assert set(body.keys()) == {"error"}
    assert set(body["error"].keys()) == {"message", "type", "param", "code"}
    assert body["error"]["type"] == type_


def test_constructor_overrides_attach_message_param_code() -> None:
    exc = BadRequestError("bad model", param="model", code="model_not_found")
    body = exc.to_response()
    assert exc.status_code == 400
    assert body["error"]["message"] == "bad model"
    assert body["error"]["param"] == "model"
    assert body["error"]["code"] == "model_not_found"
    assert body["error"]["type"] == "invalid_request_error"


def test_defaults_used_when_no_overrides() -> None:
    exc = AuthenticationError()
    assert exc.to_response() == {
        "error": {
            "message": "Incorrect API key provided.",
            "type": "invalid_request_error",
            "param": None,
            "code": "invalid_api_key",
        }
    }


def test_fastapi_handler_renders_envelope_with_status() -> None:
    """The handler wired in main.py surfaces a raised domain error at its status."""

    from batch_llm_api.main import app

    @app.get("/__raise_bad_request__")
    async def _raise() -> None:
        raise BadRequestError("no slash in model", param="model")

    # Sanity: assert this overrides the default 500-on-Exception behaviour.

    client = TestClient(app, raise_server_exceptions=True)
    response = client.get("/__raise_bad_request__")
    assert response.status_code == 400
    assert response.json() == {
        "error": {
            "message": "no slash in model",
            "type": "invalid_request_error",
            "param": "model",
            "code": "invalid_request",
        }
    }


def test_fastapi_does_not_intercept_other_exceptions() -> None:
    """Only BatchAPIError subclasses go through our handler; plain exceptions stay 500s."""

    from batch_llm_api.main import app

    @app.get("/__raise_plain__")
    async def _raise() -> None:
        raise RuntimeError("boom")

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/__raise_plain__")
    assert response.status_code == 500


def test_fastapi_handler_preserves_httpexception_semantics() -> None:
    """FastAPI's own HTTPException still wins; our handler is scoped to BatchAPIError."""
    from fastapi import HTTPException

    from batch_llm_api.main import app

    @app.get("/__raise_httpexception__")
    async def _raise() -> None:
        raise HTTPException(status_code=503, detail="unavailable")

    client = TestClient(app, raise_server_exceptions=True)
    response = client.get("/__raise_httpexception__")
    assert response.status_code == 503
    assert response.json()["detail"] == "unavailable"
