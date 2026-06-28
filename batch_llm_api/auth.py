"""Bearer auth dependency for ``/v1/*`` routes (spec §5).

Caller identity is a single bearer token validated against
``AUTHORIZED_API_KEYS`` (comma-separated in ``.env``). ``/healthz`` is the only
unauthenticated route. The key-set is derived from ``settings`` through
``get_authorized_keys`` so integration tests can override it via
``app.dependency_overrides`` without touching ``.env`` / ``Settings``.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header

from batch_llm_api.config import settings
from batch_llm_api.errors import AuthenticationError

__all__ = ["build_key_set", "get_authorized_keys", "require_api_key"]

_BEARER_PREFIX = "Bearer "


def build_key_set(raw: str) -> frozenset[str]:
    """Split a comma-separated ``AUTHORIZED_API_KEYS`` into a unique key set.

    Whitespace around each key is trimmed; empty fragments are dropped so a
    trailing comma or stray blank line doesn't become "empty key is valid".
    """
    return frozenset(k.strip() for k in raw.split(",") if k.strip())


def get_authorized_keys() -> frozenset[str]:
    """FastAPI dependency returning the currently configured valid caller keys.

    Splitting is decoupled from ``Settings`` so tests can override this single
    provider and the rest of the app picks it up deterministically.
    """
    return build_key_set(settings.authorized_api_keys)


async def require_api_key(
    authorization: Annotated[str | None, Header()] = None,
    keys: frozenset[str] = Depends(get_authorized_keys),
) -> None:
    """Validate ``Authorization: Bearer <key>`` against the caller key set.

    Raises ``AuthenticationError`` (401, OpenAI-shaped) for a missing, malformed,
    or unknown token. The token value is never logged (spec §7); we only return
    on success. The valid-key set is injected via ``get_authorized_keys`` so
    tests override it through ``app.dependency_overrides``.
    """
    if not authorization:
        raise AuthenticationError(
            "Missing Authorization header. Expected 'Bearer <key>'.",
            code="missing_authorization",
        )
    if not authorization.startswith(_BEARER_PREFIX):
        raise AuthenticationError(
            "Malformed Authorization header. Expected 'Bearer <key>'.",
            code="malformed_authorization",
        )
    token = authorization[len(_BEARER_PREFIX) :].strip()
    if not token or token not in keys:
        raise AuthenticationError()
