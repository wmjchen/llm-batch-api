"""Bearer auth dependency (auth.py) — T4.

Exercises the ``require_api_key`` dependency in isolation: a minimal FastAPI app
is built per-test with the ``BatchAPIError`` handler wired and a single protected
``/v1/probe`` route. The valid-key set is injected through
``app.dependency_overrides[get_authorized_keys]`` so no ``.env`` / ``Settings``
mutation is needed (and no real Postgres is required — the dependency never
touches the DB). ``/healthz`` is mounted via the real health router to assert it
stays open without any Authorization header.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from batch_llm_api.api.health import router as health_router
from batch_llm_api.auth import build_key_set, get_authorized_keys, require_api_key
from batch_llm_api.errors import BatchAPIError

VALID_KEYS: frozenset[str] = frozenset({"secret-key", "second-key"})


def _build_app() -> FastAPI:
    """Construct a throwaway app with health, the error handler, and a probe."""
    app = FastAPI()
    app.include_router(health_router)

    @app.exception_handler(BatchAPIError)
    async def _handle(_request, exc: BatchAPIError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_response())

    @app.get("/v1/probe")
    async def _probe(_: None = Depends(require_api_key)) -> dict[str, str]:
        return {"ok": "1"}

    return app


@pytest.fixture
def app() -> FastAPI:
    a = _build_app()
    a.dependency_overrides[get_authorized_keys] = lambda: VALID_KEYS
    yield a
    a.dependency_overrides.clear()


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c


# --- key-set derivation (pure unit) ---


def test_build_key_set_strips_whitespace_and_drops_empties() -> None:
    assert build_key_set(" a , , b ,") == frozenset({"a", "b"})


def test_build_key_set_empty_string_yields_empty_set() -> None:
    assert build_key_set("") == frozenset()
    assert build_key_set(" , , ") == frozenset()


# --- /healthz stays open (spec §5: only unauthenticated route) ---


def test_healthz_open_without_authorization(client: TestClient) -> None:
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


# --- /v1/probe requires bearer auth ---


def test_probe_missing_header_is_401(client: TestClient) -> None:
    r = client.get("/v1/probe")
    assert r.status_code == 401
    body = r.json()
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["code"] == "missing_authorization"
    assert body["error"]["param"] is None


def test_probe_basic_scheme_rejected_as_malformed(client: TestClient) -> None:
    r = client.get("/v1/probe", headers={"Authorization": "Basic xyz"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "malformed_authorization"


def test_probe_lowercase_bearer_rejected_as_malformed(client: TestClient) -> None:
    # Scheme must be exactly "Bearer" — case-sensitive per OAuth/HTTP.
    r = client.get("/v1/probe", headers={"Authorization": "bearer secret-key"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "malformed_authorization"


def test_probe_unknown_key_is_401_invalid_api_key(client: TestClient) -> None:
    r = client.get("/v1/probe", headers={"Authorization": "Bearer not-a-known-key"})
    assert r.status_code == 401
    body = r.json()["error"]
    assert body["code"] == "invalid_api_key"
    assert body["type"] == "invalid_request_error"


def test_probe_valid_key_passes(client: TestClient) -> None:
    r = client.get("/v1/probe", headers={"Authorization": "Bearer secret-key"})
    assert r.status_code == 200
    assert r.json() == {"ok": "1"}


def test_probe_second_valid_key_passes(client: TestClient) -> None:
    r = client.get("/v1/probe", headers={"Authorization": "Bearer second-key"})
    assert r.status_code == 200


def test_probe_token_whitespace_around_value_is_trimmed(client: TestClient) -> None:
    r = client.get("/v1/probe", headers={"Authorization": "Bearer   secret-key   "})
    assert r.status_code == 200


def test_probe_empty_bearer_token_is_401(client: TestClient) -> None:
    r = client.get("/v1/probe", headers={"Authorization": "Bearer "})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"


# --- override plumbing: a different key set takes effect ---


def test_dependency_override_swaps_valid_keys(app: FastAPI, client: TestClient) -> None:
    # Original set authenticates.
    assert (
        client.get("/v1/probe", headers={"Authorization": "Bearer secret-key"}).status_code == 200
    )

    # Swap to a brand-new set; old key now rejected, new one accepted.
    app.dependency_overrides[get_authorized_keys] = lambda: frozenset({"rotated"})
    assert (
        client.get("/v1/probe", headers={"Authorization": "Bearer secret-key"}).status_code == 401
    )
    assert client.get("/v1/probe", headers={"Authorization": "Bearer rotated"}).status_code == 200


def test_error_never_echoes_token_in_message(client: TestClient) -> None:
    # Spec §7: never echo credentials back. A wrong key must not appear in body.
    r = client.get("/v1/probe", headers={"Authorization": "Bearer topsecret-leak"})
    assert r.status_code == 401
    assert "topsecret-leak" not in r.text


def test_authentication_error_default_shape_via_handler(client: TestClient) -> None:
    # The handler renders the exact OpenAI envelope from errors.py.
    r = client.get("/v1/probe", headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401
    assert r.json() == {
        "error": {
            "message": "Incorrect API key provided.",
            "type": "invalid_request_error",
            "param": None,
            "code": "invalid_api_key",
        }
    }
