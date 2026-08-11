# batch-llm-api

A standalone service that exposes an **OpenAI-compatible HTTP API surface** with
first-class batch support. It accepts standard OpenAI Batch JSONL uploads,
persists them, dispatches each line as an individual upstream request against a
configured OpenAI-compatible endpoint, enforces per-provider rate and token
budgets, and assembles the standard OpenAI `batch_results.jsonl` / error file so
a stock OpenAI SDK client can consume results without modification.

See `SPEC.md` for the authoritative behavior contract and `AGENTS.md` for
contribution conventions.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (package manager, venv, and command runner)
- Postgres (required by later tasks; provided for tests via `docker-compose.test.yml`)

## Install

```bash
uv sync
```

This creates `.venv` and resolves/installs from the committed `uv.lock`.

## Run locally

```bash
cp .env.example .env       # then edit values
uv run uvicorn batch_llm_api.main:app --reload
```

`GET /healthz` is the unauthenticated liveness probe; all `/v1/*` routes
require bearer auth (landed in later tasks).

## Configuration

All runtime config is read from `.env` via `pydantic-settings`:

| Var                     | Default | Description                                  |
| ----------------------- | ------- | -------------------------------------------- |
| `DATABASE_URL`          | -       | Postgres DSN (`postgresql+psycopg://...`).   |
| `AUTHORIZED_API_KEYS`   | -       | Comma-separated caller bearer keys.         |
| `STORAGE_DIR`           | `./storage` | Local JSONL storage root.                |
| `MAX_LINES_PER_BATCH`   | `50000` | Max lines per batch (413 on exceed).         |
| `MAX_FILE_SIZE_MB`      | `100`   | Max upload size (413 on exceed).             |
| `BATCH_RETENTION_HOURS` | `168`   | Batch retention.                             |
| `IDEMPOTENCY_TTL_HOURS` | `24`    | Idempotency-key TTL.                         |
| `WORKER_CONCURRENCY`    | `4`     | Concurrent asyncio batch-tasks; per-key RPS/TPM limiters still gate the upstream rate. |

Provider upstream profiles (base URLs and keys) live in `providers.yaml`
(not hot-reloaded; restart to apply).

## Tests

```bash
# Postgres must be up (real Postgres required for later tasks; SQLite cannot
# represent FOR UPDATE SKIP LOCKED or JSONB):
docker compose -f docker-compose.test.yml up -d postgres
export TEST_DATABASE_URL=postgresql+psycopg://batch:batch@localhost:5432/batch_test

uv run pytest -q
```

## Checks

```bash
uv run ruff check .
uv run mypy batch_llm_api
uv run pytest -q
```
