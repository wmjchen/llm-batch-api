"""Liveness endpoint.

``/healthz`` is the only unauthenticated route (spec §5); all routes under
``/v1/*`` will require bearer auth once T4 lands.
"""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}
