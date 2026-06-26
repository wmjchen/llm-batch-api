"""Central exception → OpenAI-shaped error response mapping.

Every domain error raised by route/dispatch code is a subclass of
``BatchAPIError``; ``main.py`` registers one FastAPI exception handler that
renders the standardized envelope ``{"error": {"message","type","param","code"}}``
at the documented HTTP status (spec §6, plan T3): 400/401/403/404/409/413/422/
429/500.

Subclasses pin ``status_code`` / ``type`` / ``default_code`` / ``default_message``
as class attributes and may override the concrete ``message`` / ``param`` /
``code`` per call site via constructor kwargs — that lets the boundary (e.g.
upload validation) attach a specific ``param`` without inventing a new class.
"""

from __future__ import annotations

from typing import Any


class BatchAPIError(Exception):
    """Base for all service-internal errors that map to an OpenAI-shaped response."""

    status_code: int = 500
    type: str = "api_error"
    default_code: str | None = "internal_error"
    default_message: str = "Internal server error."

    def __init__(
        self,
        message: str | None = None,
        *,
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        self.message: str = message if message is not None else self.default_message
        self.code: str | None = code if code is not None else self.default_code
        self.param: str | None = param
        super().__init__(self.message)

    def to_response(self) -> dict[str, Any]:
        """Render the OpenAI error envelope for the HTTP layer."""
        return {
            "error": {
                "message": self.message,
                "type": self.type,
                "param": self.param,
                "code": self.code,
            }
        }


class BadRequestError(BatchAPIError):
    """400 — malformed or invalid request (e.g. bad model-prefix, oversized input)."""

    status_code = 400
    type = "invalid_request_error"
    default_code = "invalid_request"
    default_message = "Invalid request."


class AuthenticationError(BatchAPIError):
    """401 — missing/unknown bearer key (spec §5)."""

    status_code = 401
    type = "invalid_request_error"
    default_code = "invalid_api_key"
    default_message = "Incorrect API key provided."


class PermissionDeniedError(BatchAPIError):
    """403 — caller authenticated but not allowed to perform the action."""

    status_code = 403
    type = "invalid_request_error"
    default_code = "forbidden"
    default_message = "Forbidden."


class NotFoundError(BatchAPIError):
    """404 — batch/file/batch_line not found for the given id."""

    status_code = 404
    type = "invalid_request_error"
    default_code = "not_found"
    default_message = "Not found."


class ConflictError(BatchAPIError):
    """409 — idempotency body-hash mismatch (spec §6 idempotency)."""

    status_code = 409
    type = "invalid_request_error"
    default_code = "conflict"
    default_message = "Idempotency key already in use with a different request body."


class PayloadTooLargeError(BatchAPIError):
    """413 — uploaded file exceeds MAX_FILE_SIZE_MB / MAX_LINES_PER_BATCH (spec §6)."""

    status_code = 413
    type = "invalid_request_error"
    default_code = "file_too_large"
    default_message = "File exceeds the size or line-count limit."


class UnprocessableEntityError(BatchAPIError):
    """422 — semantically invalid request body that survived schema parse."""

    status_code = 422
    type = "invalid_request_error"
    default_code = "unprocessable"
    default_message = "Unprocessable entity."


class RateLimitError(BatchAPIError):
    """429 — inbound or downstream rate limit (outbound 429s pause, not surface here)."""

    status_code = 429
    type = "rate_limit_error"
    default_code = "rate_limit_exceeded"
    default_message = "Rate limit exceeded."


class InternalServerError(BatchAPIError):
    """500 — unexpected service fault."""

    status_code = 500
    type = "api_error"
    default_code = "internal_error"
    default_message = "Internal server error."


__all__ = [
    "AuthenticationError",
    "BadRequestError",
    "BatchAPIError",
    "ConflictError",
    "InternalServerError",
    "NotFoundError",
    "PayloadTooLargeError",
    "PermissionDeniedError",
    "RateLimitError",
    "UnprocessableEntityError",
]
