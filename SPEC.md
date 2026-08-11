# Spec: OpenAI-Compatible Batch Inference Shimming Layer

## 1. Product requirements

A standalone service that exposes an OpenAI-compatible HTTP API surface (`/v1/batches`, `/v1/files`, plus a transparent proxy for non-batch `/v1/*` endpoints). For batch requests, it accepts a standard OpenAI Batch JSONL upload, persists it, dispatches each line as an individual upstream request against a configured OpenAI-compatible endpoint, enforces provider rate and token budgets, and assembles the standard OpenAI `batch_results.jsonl` / error file so a stock OpenAI SDK client can consume results without modification.

- Full lifecycle parity: `validating → in_progress → finalizing → completed | failed | expired | cancelling | cancelled`.
- File API parity (upload, list, retrieve, content, delete) — locally stored on FS.
- Chat completions and embeddings batch endpoints (`/v1/chat/completions`, `/v1/embeddings`) supported.
- Non-batch requests proxied transparently to the resolved upstream provider.
- Custom `Idempotency-Key` header on `POST /v1/batches` (documented extension).

## 2. User stories & acceptance criteria

**US-1: Drop-in SDK compatibility.**
A developer changes only `base_url` in an OpenAI SDK client to point at this service. *AC*: `client.batches.create(...)`, `.retrieve(...)`, `.list(...)`, `.cancel(...)`, `client.files.content(output_file_id)` all succeed and return shapes byte-compatible with OpenAI's documented objects.

**US-2: Batch dispatch under free-tier limits.**
Given a provider profile set to `rps=0.83, tpm=25000`, a 5,000-line batch completes without ever exceeding those limits at the upstream. *AC*: observed upstream request rate ≤ rps; observed upstream TPM ≤ tpm in any 60s window; batch eventually reaches `completed`; `request_counts` is accurate.

**US-3: Idempotent create.**
Same `Idempotency-Key` + same body retried within 24h returns the original `batch_id` and does not enqueue a second batch. *AC*: only one row in batches table; identical response returned.

**US-4: Transparent proxy.**
`POST /v1/chat/completions` (non-batch) is forwarded to the upstream resolved by model prefix. *AC*: response is the upstream response verbatim (status, headers, body); no rate limiter applied.

**US-5: Pause and resume on budget exhaustion.**
When upstream returns 429 for token-limit reasons, the batch enters paused state and resumes once the window recovers. *AC*: batch status does not go to `failed`; resumes dispatch within 5 minutes; previously-completed lines are not re-sent.

## 3. Core flows

**Create batch:**
1. `POST /v1/batches` with `input_file_id` pointing at an already-uploaded file (purpose=batch).
2. Validate: file exists, is processed, ≤ `.env`-defined `MAX_LINES_PER_BATCH` (default 50,000) and ≤ 100MB. **Fail the whole batch at validation** if any line is malformed JSON / missing required fields (`custom_id`, `method`, `url`, `body`).
3. Check Idempotency-Key: if present in `idempotency` table within 24h TTL, return existing batch.
4. Parse each line; group by resolved provider (from `body.model` prefix). Persist one `batch` row + one `batch_line` row per line.
5. Return OpenAI-shaped Batch object with `status: validating`. The dispatcher flips the batch to `in_progress` on pickup (callers may briefly see `validating`).

**State machine** (every transition is a guarded atomic `UPDATE … WHERE status=$expected`):
```
validating ──► in_progress ──► finalizing ──► completed
                 │  ▲   (pause: internal paused_until set, status stays in_progress; scheduler resumes when paused_until <= now)
                 ▼
        (TPM 429) pause → release worker slot → resume after 60s
validating ──► failed            (validation error)
in_progress ──► cancelling ──► cancelled   (marks remaining pending lines cancelled)
in_progress ──► failed            (service_restart only, on startup scan)
in_progress ──► expired           (expires_at exceeded, via sweep)
```

**Dispatch (per-batch worker — one dispatcher process, `WORKER_CONCURRENCY` = concurrent asyncio batch tasks):**
1. Pick the next unprocessed `batch_line` (status=pending) for the batch, claiming it atomically via `SELECT … FOR UPDATE SKIP LOCKED` → `in_progress`.
2. Resolve provider/model from `body.model`: split on `/` — first segment is the `providers.yaml` provider key, remainder is upstream model name. Models with no `/` prefix are rejected with `400 invalid_request_error` (`param=model`).
3. Select an API key from that provider's pool (round-robin), draw on that key's rate limiter and token bucket.
4. If insufficient RPS budget: pace (true min interval = `ceil(1 / rps * 1000)ms` enforced as an asyncio hold before send). Hold the line.
5. If insufficient TPM budget: set `batch.paused_until = now + 60s`, release the worker slot so other batches/providers can progress. The scheduler skips batches with `paused_until > now`, resuming the batch once the 60s window recovers. Caller-visible status remains `in_progress`.
6. Send upstream request directly (no OpenAI SDK in the dispatch path — just `httpx`).
7. On 2xx: debit token bucket from response `usage` (replacing any pre-send estimate — see §6 token-counting), record `batch_line.response`, mark completed.
8. On 429/5xx: exponential backoff `1s, 2s, 4s, 8s, … capped 300s`. Honor `Retry-After` if present. After cap, set `paused_until = now + 60s` and release the worker slot (still `in_progress` to callers) and resume per the pause/resume policy.
9. On 4xx (non-429): record the error against that line (OpenAI's `failed` semantics), continue other lines.
10. Once all lines resolved: assemble `/v1/files` output JSONL (and errors JSONL if any), set `output_file_id` / `error_file_id`, transition `finalizing → completed`, populate `request_counts`.

**Retrieve / list / cancel:** straightforward DB reads; cancel transitions to `cancelling` then `cancelled`; in-flight dispatch checks the cancellation flag between lines.

**Proxy (non-batch):** Stream the request body through to the resolved upstream; stream response back. No rate limiting.

## 4. Data model

Postgres. Tables:

- `batches` — mirror OpenAI Batch object fields: `id`, `object='batch'`, `endpoint`, `input_file_id`, `completion_window`, `status`, `output_file_id`, `error_file_id`, `created_at`, `in_progress_at`, `expires_at`, `finalizing_at`, `completed_at`, `failed_at`, `expired_at`, `cancelling_at`, `cancelled_at`, `request_counts_total`, `request_counts_completed`, `request_counts_failed`, `errors` (JSONB), `metadata` (JSONB), `paused_until` (nullable, internal), `idempotency_key` (nullable, unique).
- `files` — `id`, `object='file'`, `bytes`, `created_at`, `filename`, `purpose` (`batch`|`batch_output`|`batch_error`|`fine-tune` rejected), `status` (`uploaded`|`processed`|`error`), `content_path` (absolute under `STORAGE_DIR`). The `/v1/files` wire shape emits `batch_error` as `batch_output`, because the official `openai` SDK's `FileObject.purpose` literal does not admit `batch_error` (byte-compatibility requirement, US-1). The DB stores `batch_error` to distinguish error files for internal/admin queries.
- `batch_lines` — `id`, `batch_id`, `line_no`, `custom_id`, `method`, `url`, `body` (JSONB), `provider`, `upstream_model`, `status` (`pending`|`in_progress`|`completed`|`failed`|`cancelled`), `response` (JSONB nullable), `error` (JSONB nullable), `updated_at`.
- `idempotency` — `key` (PK), `batch_id`, `body_hash`, `created_at`, `expires_at`. Body hash = SHA-256 hex of canonical JSON (sorted keys) over the full request body incl. `input_file_id`.

Durable queue: Postgres list-based queue using `SELECT … FOR UPDATE SKIP LOCKED` on `batch_lines WHERE status='pending'` — no Redis needed for v1. (Redis stays available as an option for later.) Per-key RPS/TPM limiters are in-memory singletons in the single dispatcher process; scaling to multiple worker processes would require externalizing these into Postgres/Redis (out of scope for v1).

**State-machine guard:** every batch/line status transition is an atomic `UPDATE … WHERE id=$1 AND status=$expected` (optimistic concurrency) to prevent illegal transitions.

**Expiry:** `expires_at = created_at + completion_window`; only the `24h` completion window is accepted. A periodic sweep transitions overdue `in_progress` batches → `expired`.

File layout under `STORAGE_DIR` (default `./storage`):
```
storage/
  input/{file_id}.jsonl
  output/{file_id}.jsonl
  error/{file_id}.jsonl
```

## 5. Permissions / auth

- Single-tenant. Caller authentication: `Authorization: Bearer <key>` checked against `AUTHORIZED_API_KEYS` (comma-separated in `.env`). All routes under `/v1/*` require this header except `/healthz`.
- No per-user isolation (single tenant).
- Upstream provider keys held by the service, configured in `providers.yaml` — never exposed to callers.

## 6. Edge cases

- **Token counting (reserve-then-reconcile):** TPM budgeting must happen *before* send but real usage arrives *after*. Therefore: pre-send, estimate prompt tokens via `tiktoken` and **reserve** against the per-key 60s TPM window; post-response, **replace** the reservation with `usage.total_tokens` if `usage` is present, otherwise keep the estimate.
- **Sub-second rate pacing:** Each API key has a token-bucket limiter configured `rps=0.83`; minimum inter-request interval = `ceil(1/rps * 1000)ms` enforced as an asyncio hold before send.
- **Budget exhaustion mid-batch:** Batch enters internal paused state, `paused_until = now + 60s`, and **releases the worker slot** so other batches/providers can progress. Scheduler skips batches with `paused_until > now`, resuming once the 60s window recovers. Status seen by caller remains `in_progress`.
- **Persistent per-line failure:** Line marked `failed` in `batch_lines` with error body; included in `batch_errors.jsonl`; batch still completes if other lines succeed.
- **Service restart:** In-flight batches marked `failed` with `error.code = 'service_restart'` on next startup scan (per stated non-goal). *Pause/resume is only for service-controlled pauses, not crashes. Resume across restarts is an explicit non-goal.*
- **Malformed input line at create time:** Whole batch → `failed` at validation; `errors.data` lists the offending line numbers; input file retained per retention policy.
- **Model with no `/` prefix:** Rejected with `400 invalid_request_error` (`param=model`); resolution requires a `provider/model` split.
- **Large files (>100MB or 50k lines):** Rejected at upload (413) with OpenAI-shaped error.
- **Output file assembly:** Append-per-line as responses arrive, not buffered in memory — final upload is a rename/atomic move.
- **Idempotency body mismatch:** Same key, different body hash (SHA-256 of canonical JSON, sorted keys, over the full body incl. `input_file_id`) → 409 Conflict.
- **Cancel during paused state:** Allowed; transitions `cancelling → cancelled`, peeks queue marks remaining `pending` lines `cancelled`.
- **File deletion while referenced:** Refused if the file is referenced by a non-terminal batch (OpenAI parity).

## 7. Non-goals

- Multi-tenancy / per-user isolation.
- Fine-tuning batches.
- Non-OpenAI-shaped upstreams (Anthropic native, Gemini native — only OpenAI-compatible `/v1/chat/completions` and `/v1/embeddings` upstreams).
- Streaming (batch is inherently non-streaming; non-batch proxy may stream transparently without comprehension).
- Webhook delivery of completion events (OpenAI optional `completion_window` webhook not implemented).
- Resuming in-flight batches across service restarts (explicitly stated).
- Web UI in v1 — *leave the architecture open* so a read-only admin/stats view can be added later without rework (route mount point reserved under `/admin`).

## 8. Deployment assumptions

- **Stack:** Python 3.11+, **uv** (package manager, venv, and command runner — `uv sync`/`uv run`; lockfile committed), FastAPI, `httpx` for upstream calls, `pydantic` v2 + `pydantic-settings`, SQLAlchemy 2 (async) + psycopg3, Alembic for migrations, `tiktoken` for fallback token counting, `aiofiles` for JSONL streaming, `tenacity` for backoff, `structlog` for structured logging.
- **Topology:** A single combined process running uvicorn (FastAPI) with the dispatcher spawned in the app lifespan (asyncio tasks). One dispatcher process; `WORKER_CONCURRENCY` = number of concurrent asyncio batch-tasks (default 4 — absorbs the in-slot retry backoff of a throttled batch so it can't freeze the queue; per-key RPS/TPM limiters still gate the upstream rate, so concurrency buys absorption, never higher per-key throughput). Per-key RPS/TPM limiters are in-memory singletons in that process. Scaling to multiple worker processes is deferred (would require externalizing limiters). docker-compose later.
- **Dependencies:** Postgres required. Redis optional (not in v1). Local filesystem under `STORAGE_DIR`. S3-compatible storage deferred.
- **Environment:** Linux server in user's infra. No cloud-specific dependencies. TLS terminated by a reverse proxy (nginx/caddy) in front of uvicorn (operator-provided).
- **Config:** `.env` for `DATABASE_URL`, `AUTHORIZED_API_KEYS`, `STORAGE_DIR`, `MAX_LINES_PER_BATCH` (default 50000), `MAX_FILE_SIZE_MB` (default 100), `BATCH_RETENTION_HOURS` (default 168 = 7d), `IDEMPOTENCY_TTL_HOURS` (default 24), `WORKER_CONCURRENCY` (default 4 batch-tasks, configurable). `providers.yaml` for provider profiles (not hot-reloaded; restart to apply), schema:
  ```yaml
  providers:
    - name: openai            # model prefix: bodies use "openai/gpt-4o-mini"
      base_url: https://api.openai.com/v1
      keys:
        - key: sk-...
          rps: 0.83
          tpm: 25000
  ```

---

## Resolved design decisions

- **Postgres-only queue vs. Redis.** Postgres `SKIP LOCKED` for v1 — simpler, survives restarts, avoids a moving part. Redis stays optional.
- **Single dispatcher process.** Per-key RPS/TPM limiters are in-memory singletons; therefore one dispatcher process with `WORKER_CONCURRENCY` concurrent asyncio batch-tasks. Multi-process scaling (externalized limiters) is out of scope for v1.
- **Pause releases the worker slot.** On TPM exhaustion the batch sets `paused_until = now+60s` and yields the slot rather than holding it, so a paused batch cannot starve others at low concurrency. Caller still sees `in_progress`.
- **Service-restart kills in-flight batches.** Explicitly accepted. Startup scan marks non-terminal batches `failed` with `error.code='service_restart'`. Resume across restarts is an explicit non-goal (a small future addition since `batch_lines` persist per-line status).
- **`batch_lines.status` includes `cancelled`** so the cancel flow can mark remaining pending lines precisely.
- **Models require a `/` prefix** (`provider/model`); missing prefix → `400 invalid_request_error`.
- **`validating → in_progress`** is flipped by the scheduler on pickup; callers may briefly see `validating`.
- **Expiry:** `expires_at = created_at + completion_window` (24h only); sweep transitions overdue `in_progress` → `expired`.
- **File deletion refused** while the file is referenced by a non-terminal batch.
- **No inbound API rate limiting** (single-tenant, accepted).
