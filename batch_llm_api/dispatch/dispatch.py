"""Per-line dispatch: RPS pace, TPM reserve, send, retry/backoff (spec §3; plan T12).

The worker (``dispatch/worker.py``) claims a ``BatchLine`` (or picks up an
``in_progress`` one left by a pause) and hands it here.  ``dispatch_line``
runs the full per-request sequence from spec §3 steps 2-9:

  2. Resolve provider/key (round-robin already happened at create time; we
     re-resolve to pick the next key for *this* send).
  3. RPS pace — hold the slot (spec §3.4).
  4-5. TPM reserve — on failure, set ``paused_until`` and signal the worker
     to release the slot (spec §3.5).
  6. Send via httpx (no OpenAI SDK in the dispatch path, spec §3).
  7. On 2xx: reconcile token debit from ``usage``, mark completed.
  8. On 429/5xx: exponential backoff 1,2,4,…,capped 300s, honour
     ``Retry-After``.  After the cap is exhausted: pause + release slot.
  9. On 4xx (non-429): record the error, mark line failed, continue.

Token counting follows the reserve-then-reconcile protocol (spec §6 / T8):
the estimate is reserved *before* send; real ``usage.total_tokens`` replaces
it post-response.  No double-debit.
"""

from __future__ import annotations

import enum
from datetime import timedelta
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from batch_llm_api.dispatch import state
from batch_llm_api.limiters import Clock, get_limiters
from batch_llm_api.models import Batch, BatchLine
from batch_llm_api.providers import get_registry
from batch_llm_api.tokencount import estimate_prompt_tokens

log = structlog.get_logger(__name__)

# Exponential backoff sequence for 429/5xx (spec §3 step 8).
# Each entry is the delay before the *next* retry.  After the last entry is
# used and the request still fails, the batch pauses (``paused_until =
# now + 60s``) and the worker slot is released.
_RETRY_DELAYS: list[float] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 300]

# Spec §3.8: after backoff is exhausted, pause for 60s.
_PAUSE_SECONDS = 60


class LineOutcome(enum.Enum):
    """Outcome of ``dispatch_line`` — drives the worker loop's branching."""

    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"
    CANCELLED = "cancelled"


async def dispatch_line(
    line: BatchLine,
    *,
    session: AsyncSession,
    client: httpx.AsyncClient,
    clock: Clock,
) -> LineOutcome:
    """Dispatch a single ``in_progress`` batch line against the upstream.

    The line must already be ``in_progress`` (claimed via
    ``state.claim_pending_line`` or picked up by ``state.find_in_progress_line``
    on resume).  This function performs RPS pacing, TPM reservation, the HTTP
    send with retry/backoff, token reconciliation, and the terminal state
    transition.  It never commits the session itself — ``state.*`` helpers
    own their commit boundaries.

    Returns ``PAUSED`` when the batch should release its worker slot
    (TPM exhaustion or retry-cap).  The line stays ``in_progress`` and the
    scheduler resumes it once ``paused_until`` has passed.  Returns
    ``CANCELLED`` when the batch left ``in_progress`` while a retry was
    backing off — the claimed line is flipped to ``cancelled`` and no
    further upstream request is sent for it.
    """
    # --- resolve provider/key (spec §3 step 2-3) ---
    resolved = get_registry().resolve(f"{line.provider}/{line.upstream_model}")
    rps_limiter, tpm_limiter = get_limiters().for_key(
        resolved.provider,
        resolved.key_index,
        resolved.rps,
        resolved.tpm,
    )

    # --- RPS pace: hold the slot (spec §3.4) ---
    await rps_limiter.acquire()

    # --- TPM reserve (spec §6: reserve-then-reconcile) ---
    estimate = estimate_prompt_tokens(line.body, resolved.upstream_model)
    tpm_result = await tpm_limiter.reserve(estimate)

    if not tpm_result.ok:
        # TPM exhausted: pause and release the slot (spec §3.5).
        # The line stays in_progress; on resume the worker re-dispatches it.
        until = clock.now() + timedelta(seconds=_PAUSE_SECONDS)
        await state.mark_paused(session, line.batch_id, until=until)
        log.info(
            "dispatch.tpm_paused",
            batch_id=line.batch_id,
            line_id=line.id,
            estimate=estimate,
        )
        return LineOutcome.PAUSED

    reservation = tpm_result.reservation
    assert reservation is not None  # ok=True guarantees a reservation

    # --- send (spec §3 step 6) with retry/backoff (step 8) ---
    # line.url is the full OpenAI path (e.g. /v1/chat/completions); copy_with
    # replaces base_url's path so /v1 isn't duplicated.
    url = str(httpx.URL(resolved.base_url).copy_with(path=line.url))
    headers = {"Authorization": f"Bearer {resolved.key.get_secret_value()}"}

    # The caller's body.model carries the ``provider/`` prefix (spec §3.2);
    # resolution already split it into ``line.upstream_model``. The upstream
    # never sees our prefix — send a shallow copy with the stripped model so
    # we never mutate the persisted ``line.body``.
    upstream_body = {**line.body, "model": resolved.upstream_model}

    for attempt in range(len(_RETRY_DELAYS) + 1):  # initial send + retries
        try:
            response = await client.post(url, json=upstream_body, headers=headers)
        except httpx.TransportError as exc:
            # Network-layer failure (connect/DNS/timeout): no HTTP signal, but
            # just as transient as 429/5xx, so it shares that escalation path
            # (minus Retry-After, which needs a response).  An unhandled
            # exception here kills the worker task and the scanner would
            # re-pick the batch in a hot 0.5s loop until the upstream recovers.
            if attempt < len(_RETRY_DELAYS):
                if await _batch_left_in_progress(session, line.batch_id):
                    await state.line_to_cancelled(session, line.id)
                    return LineOutcome.CANCELLED
                delay = float(_RETRY_DELAYS[attempt])
                log.info(
                    "dispatch.retry_transport",
                    batch_id=line.batch_id,
                    line_id=line.id,
                    attempt=attempt + 1,
                    delay=delay,
                    error=str(exc),
                )
                await clock.sleep(delay)
                continue
            until = clock.now() + timedelta(seconds=_PAUSE_SECONDS)
            await state.mark_paused(session, line.batch_id, until=until)
            log.info(
                "dispatch.transport_exhausted",
                batch_id=line.batch_id,
                line_id=line.id,
                attempts=attempt + 1,
                error=str(exc),
            )
            return LineOutcome.PAUSED

        # --- 2xx: reconcile + complete (spec §3 step 7) ---
        if 200 <= response.status_code < 300:
            usage = _extract_usage(response)
            await tpm_limiter.reconcile(reservation, usage)
            await state.line_to_completed(
                session,
                line.id,
                response=_build_response_envelope(response),
            )
            return LineOutcome.COMPLETED

        # --- 4xx non-429: permanent failure (spec §3 step 9) ---
        if 400 <= response.status_code < 500 and response.status_code != 429:
            # Keep the TPM estimate (no usage on error responses).
            await state.line_to_failed(
                session,
                line.id,
                error=_extract_error(response),
            )
            log.info(
                "dispatch.line_failed",
                batch_id=line.batch_id,
                line_id=line.id,
                status_code=response.status_code,
            )
            return LineOutcome.FAILED

        # --- 429 / 5xx: retryable (spec §3 step 8) ---
        if attempt < len(_RETRY_DELAYS):
            if await _batch_left_in_progress(session, line.batch_id):
                await state.line_to_cancelled(session, line.id)
                return LineOutcome.CANCELLED
            delay = _compute_delay(attempt, response.headers, clock)
            log.info(
                "dispatch.retry",
                batch_id=line.batch_id,
                line_id=line.id,
                attempt=attempt + 1,
                delay=delay,
                status_code=response.status_code,
            )
            await clock.sleep(delay)
        else:
            # Backoff exhausted → pause + release slot (spec §3.8).
            until = clock.now() + timedelta(seconds=_PAUSE_SECONDS)
            await state.mark_paused(session, line.batch_id, until=until)
            log.info(
                "dispatch.retry_exhausted",
                batch_id=line.batch_id,
                line_id=line.id,
                attempts=attempt + 1,
            )
            return LineOutcome.PAUSED

    # Unreachable — the loop always returns.
    return LineOutcome.FAILED


# --- helpers -----------------------------------------------------------------


async def _batch_left_in_progress(session: AsyncSession, batch_id: str) -> bool:
    """True when the batch was cancelled/expired/failed while a line backed off.

    Spec §3's "in-flight lines finish on their own" covers the request already
    in flight; it does not license up to ~13 minutes of retries against a
    cancelled batch.  Re-read with ``populate_existing`` so a cancel committed
    by the API route isn't masked by this session's identity map (mirrors the
    worker's between-lines check in ``worker._dispatch_loop``).
    """
    status = await session.scalar(
        select(Batch.status)
        .where(Batch.id == batch_id)
        .execution_options(populate_existing=True)
    )
    return status != "in_progress"


def _compute_delay(
    attempt: int,
    headers: httpx.Headers,
    clock: Clock,
) -> float:
    """Exponential backoff for 429/5xx, honouring ``Retry-After`` (spec §3.8).

    The base delay is ``_RETRY_DELAYS[attempt]`` (1, 2, 4, …, 300).  If the
    upstream sends ``Retry-After`` (delta-seconds or HTTP-date), we take the
    *max* of the base and the header value so we never under-wait.
    """
    delay = float(_RETRY_DELAYS[attempt])
    retry_after = _parse_retry_after(headers, clock)
    if retry_after is not None:
        delay = max(delay, retry_after)
    return delay


def _parse_retry_after(headers: httpx.Headers, clock: Clock) -> float | None:
    """Parse ``Retry-After`` as delta-seconds or HTTP-date.

    Returns ``None`` when the header is absent or unparseable.  HTTP-date
    values are converted to a relative delay from ``clock.now()`` so they
    compose with the injectable clock in tests.
    """
    raw = headers.get("retry-after")
    if not raw:
        return None
    # Delta-seconds (most common).
    try:
        return float(raw)
    except ValueError:
        pass
    # HTTP-date (RFC 7231 §7.1.3).
    try:
        dt = parsedate_to_datetime(raw)
        delay = (dt - clock.now()).total_seconds()
        return max(delay, 0.0)
    except (TypeError, ValueError):
        return None


def _extract_usage(response: httpx.Response) -> int | None:
    """Pull ``usage.total_tokens`` out of a successful upstream response."""
    try:
        body = response.json()
    except Exception:
        return None
    if not isinstance(body, dict):
        return None
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return None
    total = usage.get("total_tokens")
    if isinstance(total, (int, float)):
        return int(total)
    return None


def _extract_error(response: httpx.Response) -> dict[str, Any]:
    """Extract an OpenAI-shaped error dict from an upstream error response.

    Normalizes to the ``batch_errors.jsonl`` shape (``{code, message}``) so
    T13 can write the row verbatim. The OpenAI output error envelope has two
    fields — ``code`` and ``message`` — so we synthesize ``code`` from the
    status code when the upstream body omits one, and truncate ``message``
    defensively (an unbounded upstream body shouldn't bloat the JSONL).
    """
    try:
        body = response.json()
    except Exception:
        return {
            "code": str(response.status_code),
            "message": response.text[:500] or f"HTTP {response.status_code}",
        }
    source: dict[str, Any] | None = None
    if isinstance(body, dict):
        # Standard OpenAI envelope: ``{"error": {...}}``
        err = body.get("error")
        if isinstance(err, dict):
            source = err
        # Bare error dict
        elif "message" in body:
            source = body
    if source is None:
        return {
            "code": str(response.status_code),
            "message": str(body)[:500],
        }
    # Carry through any extra fields the caller's upstream sent (``type``,
    # ``param``) so the error file round-trips richer upstream errors, but
    # guarantee the two OpenAI-required fields are present.
    normalized = dict(source)
    normalized["code"] = source.get("code") or str(response.status_code)
    msg = source.get("message")
    normalized["message"] = str(msg)[:500] if msg is not None else f"HTTP {response.status_code}"
    return normalized


def _build_response_envelope(response: httpx.Response) -> dict[str, Any]:
    """Assemble the ``response`` object for ``batch_results.jsonl`` (T13).

    OpenAI's output line carries ``{"status_code", "request_id", "body"}``;
    we store this exact envelope on the completed ``batch_line.response`` so
    finalize-time assembly doesn't need to re-hit the upstream. ``request_id``
    comes from the upstream's ``openai-request-id`` header (OpenAI's
    convention) with a fallback to ``x-request-id``; absent → ``None`` which
    the wire emits as JSON null.
    """
    request_id = response.headers.get("openai-request-id") or response.headers.get("x-request-id")
    body: Any
    try:
        body = response.json()
    except Exception:
        body = response.text[:500]
    return {
        "status_code": response.status_code,
        "request_id": request_id,
        "body": body if isinstance(body, dict) else {"body": body},
    }


__all__ = [
    "LineOutcome",
    "dispatch_line",
]
