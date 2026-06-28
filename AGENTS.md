# AGENTS.md

A guide for coding agents working in this repository. Read this before making changes.

This repo has a **spec** (`SPEC.md`) and an **implementation plan** (`plan.md`, git-ignored local artifact). The spec is the source of truth for behavior. When the spec and your intuition conflict, the spec wins. When you find a real contradiction in the spec, stop and ask.

---

## 1. Project purpose

A standalone service that exposes an **OpenAI-compatible HTTP API surface** with first-class batch support. It accepts standard OpenAI Batch JSONL uploads, persists them, dispatches each line as an individual upstream request against a configured OpenAI-compatible endpoint, enforces per-provider rate and token budgets, and assembles the standard OpenAI `batch_results.jsonl` / error file so a stock OpenAI SDK client can consume results without modification.

Surface area:
- `/v1/batches` — full batch lifecycle (create, retrieve, list, cancel).
- `/v1/files` — upload, list, retrieve, content, delete (locally stored on FS).
- `/v1/*` (catch-all, non-batch) — transparent proxy to the resolved upstream provider.
- `/healthz` — liveness, unauthenticated.
- `/admin` — route mount point **reserved** for a future read-only admin/stats view; do not implement in v1 but keep the mount available.

A drop-in SDK client should work by changing only `base_url`. Byte-compatibility with OpenAI's documented response shapes is a hard requirement, not a best-effort one.

---

## 2. Stack

Python 3.11+. **uv** is the package manager and venv runner; do not call `pip` directly — use `uv sync` (install) and `uv run <cmd>` (run anything in the project venv). The lockfile (`uv.lock`) is committed; `.venv/` is not. Do not introduce libraries outside this list without a stated reason:

- **uv** — dependency management, venv, and command runner (`uv sync`, `uv run`, `uv add`/`uv add --dev`).
- **FastAPI** — HTTP layer.
- **httpx** — all upstream HTTP calls. **No OpenAI SDK in the dispatch path** (spec §3); the SDK is a dev-only dependency used solely by the e2e test suite.
- **pydantic v2 + pydantic-settings** — schemas and config.
- **SQLAlchemy 2 (async) + psycopg3** — data access.
- **Alembic** — migrations.
- **tiktoken** — fallback prompt-token estimation for TPM budgeting.
- **aiofiles** — streaming JSONL I/O.
- **tenacity** — backoff for upstream retries.
- **structlog** — structured logging.
- **pytest + pytest-asyncio** — tests; **respx** for mocking upstream HTTP; **openai** SDK for drop-in e2e.

Config sources: `.env` (process config) + `providers.yaml` (upstream profiles, not hot-reloaded).

Runtime topology: a single combined uvicorn process with the dispatcher spawned in the app lifespan. Per-key RPS/TPM limiters are in-memory singletons in that one process. Multi-process scaling is an explicit v1 non-goal.

---

## 3. Commands

Standard commands agents should run. If any is missing from the environment, surface it rather than inventing a substitute.

```bash
# Install (editable) with dev extras — creates/updates .venv and uv.lock
uv sync

# Lint + format
uv run ruff check .
uv run ruff format .

# Typecheck
uv run mypy batch_llm_api

# Tests (Postgres must be up — see §6)
uv run pytest -q
uv run pytest tests/api/test_files.py        # a subset
uv run pytest tests/e2e                      # drop-in SDK suite

# Run the app locally
uv run uvicorn batch_llm_api.main:app --reload

# Migrations
uv run alembic upgrade head
uv run alembic downgrade base
uv run alembic revision -m "<message>"      # autogenerate; ALWAYS review

# Add a runtime / dev dependency
uv add httpx
uv add --dev respx
```

Postgres for tests is provided by `docker-compose.test.yml` and exposed via `TEST_DATABASE_URL`. Bring it up before running tests:

```bash
docker compose -f docker-compose.test.yml up -d postgres
```

**Before declaring a task done**, run `uv run ruff check .`, `uv run mypy batch_llm_api`, and the relevant `uv run pytest` subset. Do not skip these. If the correct command for a check is unclear, ask and then add it to this file.

---

## 4. Architecture conventions

### Layout

```
batch_llm_api/
  main.py              # FastAPI app, lifespan (startup scan, dispatcher), route registration
  config.py            # pydantic-settings; reads .env
  db.py                # async engine + session dependency
  models.py            # SQLAlchemy ORM (matches spec §4 exactly)
  schemas.py           # pydantic v2, OpenAI-shaped (byte-compatible)
  errors.py            # exception -> OpenAI-shaped response mapping
  auth.py              # Bearer auth dependency
  storage.py           # async FS layer under STORAGE_DIR
  providers.py         # providers.yaml loader + model resolution
  limiters.py          # per-key RPS token bucket + TPM sliding window
  tokencount.py        # tiktoken-based estimate
  api/
    health.py  files.py  batches.py  proxy.py
  dispatch/
    state.py           # guarded atomic status transitions (spec §3 state machine)
    worker.py          # WORKER_CONCURRENCY batch-tasks
    dispatch.py        # per-line claim/send/retry/pause loop
    finalize.py        # output/error JSONL assembly
    scheduler.py       # expiry sweep + startup scan
migrations/
tests/
  api/  dispatch/  e2e/
providers.yaml
.env.example
pyproject.toml
```

### State machine is sacred

Every `batches` / `batch_lines` status transition is a **guarded atomic** `UPDATE … WHERE id=$1 AND status=$expected`. Only the transitions shown in spec §3 are legal. any other transition is a bug. Implement and consume transitions only through `dispatch/state.py` helpers — never write ad-hoc `UPDATE` statements that flip a status column elsewhere.

Illegal transition attempts must no-op (update 0 rows) and be observable, not silently succeed.

### Concurrency primitives

- **Line claiming** uses `SELECT … FOR UPDATE SKIP LOCKED` on `batch_lines WHERE status='pending'`. This is the durable queue. No Redis for v1.
- **Per-key limiters** are in-memory singletons in the single dispatcher process. On TPM exhaustion the batch sets `paused_until = now+60s` and **releases the worker slot** (caller still sees `in_progress`). On RPS exhaustion the worker **paces** (asyncio hold-before-send) and keeps the slot.
- Prefer an **injectable clock** and **injectable httpx client** so dispatcher logic is unit-testable without real time or a live upstream.

### Token counting: reserve-then-reconcile (spec §6)

TPM budgeting happens *before* send; real usage arrives *after*. Therefore:
1. Pre-send: estimate prompt tokens via `tiktoken`, **reserve** against the per-key 60s TPM window.
2. Post-response: **replace** the reservation with `usage.total_tokens` if `usage` is present, otherwise keep the estimate.

Do not skip the reserve step. Do not debit twice.

### File layout on disk

```
storage/
  input/{file_id}.jsonl
  output/{file_id}.jsonl
  error/{file_id}.jsonl
```

Output JSONL is assembled by **append-per-line as responses arrive**, not buffered in memory; the final upload is an atomic rename/move.

### Route ordering

`/v1/batches` and `/v1/files` are mounted **before** the `/v1/*` catch-all proxy, or they get shadowed. The catch-all streams request body in / response out verbatim and applies **no rate limiting**.

### Reserved mount

`/admin` is reserved for a future read-only view. Do not implement it, but keep the mount point free.

---

## 5. Coding standards

- **Comments pertain to intent, not mechanics.** Avoid comments that restate what the code already says. Prefer clear names and structure to make code self-evident. Add comments only for non-obvious intent, invariants, tradeoffs, external constraints, or surprising behavior — and explain *why*, not *what*.
- **Follow existing patterns.** When creating a module, first read its neighbors; mirror their imports, typing style, and error handling. Do not import a library the codebase doesn't already use without checking `pyproject.toml` first.
- **pydantic v2 idioms** (`model_config`, `Field(...)`, `model_dump`), not v1 (`Config` class, `.dict()`).
- **SQLAlchemy 2 async idioms** (`AsyncSession`, `select(...)`, `execute`), not the legacy 1.x query API.
- **Type everything.** `mypy` must pass with no `Any` leakage beyond what the stack forces (httpx response bodies, JSONB payloads).
- **Async end-to-end.** Do not call blocking IO in async paths. File IO uses `aiofiles`; HTTP uses `httpx.AsyncClient`.
- **Never catch-and-swallow.** Caught exceptions either recover (and log) or re-raise. No `except Exception: pass`.
- **No new top-level files** that aren't already in the layout above without a strong reason. Prefer adding to an existing module.
- **One logical change per commit** when the user asks you to commit. Never commit unrelated tuning alongside a feature.

---

## 6. Testing requirements

- **Real Postgres is required for tests.** SQLite cannot represent `FOR UPDATE SKIP LOCKED` or JSONB. Use the `docker-compose.test.yml` service via `TEST_DATABASE_URL`. Do not write SQLite-based fakes to "make tests pass offline".
- **Mock the upstream with `respx`**, never with live API calls, never by monkeypatching httpx internals in a way that would diverge from real behavior.
- **Injectable clock** for anything time-sensitive: RPS pacing, the TPM sliding window, `paused_until`, `expires_at`, idempotency TTL, the expiry sweep, the startup scan. Do not call `time.time()` / `asyncio.sleep()` directly inside units under test — inject a `Clock` so tests are deterministic.
- **State-machine tests must exercise concurrency** (e.g. `asyncio.gather` of multiple claimers) to prove the guard holds, not just the happy path.
- **Byte-compatibility for OpenAI shapes.** When adding or changing a schema field, verify against the OpenAI docs (`exa_web_search_exa` is available). A field is not "done" because it is present; it is done when the official `openai` SDK round-trips it without coercion.
- **The e2e suite** (`tests/e2e`) is the proof of the five user stories in spec §2. A change that greens unit tests but breaks US-1..US-5 is not done.
- **Fail the whole batch at validation** if any line is malformed or missing required fields. Single-line resilience is a dispatch-time behavior, not a create-time one — keep these distinct in tests.
- Every PR-worthy change adds or updates tests. A bug fix without a regression test is incomplete.

---

## 7. Security rules

- **No secrets in code or logs.** Upstream provider keys live in `providers.yaml`; caller keys in `AUTHORIZED_API_KEYS`. Never log a key, bearer token, or authorization header. structlog processors must not dump request `Authorization`.
- **Upstream keys are service-held.** They are never echoed to callers, never inserted into responses, and never used as the caller's identity. The transparent proxy authenticates to the upstream using a **provider key**, not the caller's bearer.
- **Caller auth is bearer-only.** `Authorization: Bearer <key>` checked against `AUTHORIZED_API_KEYS`. `/healthz` is the only unauthenticated route. Do not add unauthenticated routes.
- **Single-tenant.** Do not add per-user isolation, user tables, or multi-tenancy. It is an explicit v1 non-goal (spec §7).
- **Validate at the boundary.** Body size (`MAX_FILE_SIZE_MB`), line count (`MAX_LINES_PER_BATCH`), file purpose, and `completion_window` (`24h` only) are enforced at upload/create. Do not push validation into the dispatcher.
- **No inbound rate limiting** in v1 (accepted non-goal). Do not add it speculatively.
- **Idempotency is a security-adjacent guarantee.** Same key + same body → same batch. Same key + different body → `409`. Body hash is SHA-256 of canonical JSON (sorted keys) over the **full body including `input_file_id`**. Don't hash a subset.
- **SQL via the ORM / parameterized statements only.** No f-string or `%` SQL. JSONB is read through typed accessors.
- **File deletion is refused** while the file is referenced by a non-terminal batch. Do not "help" by force-deleting.

---

## 8. How to make changes

1. **Read the spec section the change touches.** If the change is on the plan, read that task's goal, AC, and deps.
2. **Search before writing.** Use Grep/Glob for existing helpers (`dispatch/state.py` for transitions, `errors.py` for error mapping, `schemas.py` for shapes) before introducing new ones. Most "new" code should reuse something.
3. **Follow the task ordering in `plan.md`** when implementing planned work — the dependency DAG exists for a reason. Don't jump T12 ahead of T8/T9/T10.
4. **Make the change minimal.** Prefer editing existing files to creating new ones. Prefer extending a schema to forking it.
5. **Add or update tests** in the matching `tests/` subdir. Concurrency-sensitive changes get concurrency tests; time-sensitive changes get injectable-clock tests.
6. **Run the checks** from §3: `uv run ruff check .`, `uv run mypy batch_llm_api`, and the relevant `uv run pytest` subset. Fix what you broke before reporting done.
7. **When the user asks you to commit:** stage only the intended files, never secrets, never `plan.md`. Write a concise message matching repo style. Do not push or open a PR unless asked.

### Working with the state machine

When adding a behavior that touches batch or line status:
- Add/extend the transition in `dispatch/state.py`, not inline at the call site.
- The guard is `UPDATE … WHERE id=$1 AND status=$expected`. Return whether a row was updated; treat 0 rows as "someone else moved the state" — log and move on, do not force the transition.
- Add a test in `tests/dispatch/test_state.py` for the new transition and its illegal inverse.

### Working with upstream responses

- 2xx → reconcile token debit from `usage`, record `batch_line.response`, mark line completed.
- 4xx (non-429) → record the error against the line, mark line `failed`, **continue other lines**.
- 429 / 5xx → exponential backoff `1,2,4,8,… capped 300s`, honor `Retry-After`. After cap: `paused_until = now+60s`, release the slot. Caller-visible status stays `in_progress`.

---

## 9. What not to do

- **Do not introduce Redis** to "fix" a queue or limiter concern. Postgres `SKIP LOCKED` + in-memory limiters is the v1 design; Redis is an explicit later option.
- **Do not resume in-flight batches across service restarts.** Startup scan marks non-terminal batches `failed` with `error.code='service_restart'`. Resume-across-restarts is an explicit non-goal. Don't "improve" this.
- **Do not implement streaming for batch endpoints.** Batch is inherently non-streaming. The non-batch proxy may stream transparently without comprehension.
- **Do not add webhooks.** The OpenAI optional `completion_window` webhook is a non-goal.
- **Do not add a Web UI.** v1 is API-only. Keep `/admin` reserved but empty.
- **Do not support fine-tune batches** or non-OpenAI-shaped upstreams (Anthropic native, Gemini native). Only OpenAI-compatible `/v1/chat/completions` and `/v1/embeddings` upstreams.
- **Do not accept `completion_window` values other than `24h`.** Reject others at create.
- **Do not accept models without a `/` prefix.** Resolution requires `provider/model`; missing prefix → `400 invalid_request_error` with `param=model`.
- **Do not split a batch across providers internally** in a way that breaks the OpenAI single-batch abstraction. Lines are grouped per provider for dispatch, but the batch is one object to the caller.
- **Do not "resume" a line that was already resolved.** Pending lines are the only ones eligible for (re)dispatch; `completed`/`failed`/`cancelled` lines must not be re-sent.
- **Do not add per-user/per-tenant isolation.** Single-tenant by design.
- **Do not commit `plan.md`, `.env`, or `storage/`.** They are git-ignored for a reason.
- **Do not commit anything unless explicitly asked.** No speculative commits, no "cleanup" commits, no amends of failed commits without fixing the cause first.

---

## 10. OpenAI shape reference

When something is "OpenAI-shaped," it means byte-compatible with the official objects: `Batch`, `File`, the error envelope `{error:{message,type,param,code}}`, the `batch_results.jsonl` line shape, and the `batch_errors.jsonl` line shape. Verify against the OpenAI API docs when introducing or changing a field. When in doubt, run the matching `tests/e2e` case with the official `openai` SDK — if it parses without coercion, the shape is right.
