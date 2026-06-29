# syntax=docker/dockerfile:1.7
#
# Container image for batch-llm-api (plan T17). Built on the official uv image:
# dependencies are installed reproducibly from the committed uv.lock via
# `uv sync --frozen --no-dev`. The command runs Alembic migrations to head and
# then starts uvicorn through `uv run`, so a plain `docker compose up` brings
# the service to a /healthz-ready state without a separate init container.
#
# Reproducibility: `uv.lock` is committed (AGENTS §3); `--frozen` makes the
# image build fail rather than silently re-resolve if the lock drifts from
# `pyproject.toml`.

FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

# uv runtime flags:
#  - UV_COMPILE_BYTECODE: pre-compile .pyc in the venv for faster cold startup.
#  - UV_LINK_MODE=copy:    copy (never hardlink) deps into the venv — required
#                          because the build cache mount is a separate volume.
#  - UV_FROZEN:            refuse to mutate uv.lock at build time.
#  - UV_NO_SYNC:           `uv run` at runtime must never re-sync — the venv is
#                          baked in the image; this turns `uv run` into a pure
#                          "exec against the existing venv" with no network.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_FROZEN=1 \
    UV_NO_SYNC=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# --- Dependencies (cached independently of source) -------------------------
# Install the third-party runtime deps from uv.lock + pyproject.toml WITHOUT
# installing the project itself, so source changes never bust this layer. The
# bind mounts carry only the two files uv needs to resolve the dep graph.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project

# --- Application source -----------------------------------------------------
COPY pyproject.toml uv.lock alembic.ini ./
COPY batch_llm_api ./batch_llm_api
COPY migrations ./migrations
COPY providers.yaml ./providers.yaml

# Install the project itself into the already-populated venv (non-dev only).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# --- Runtime layout ---------------------------------------------------------
# Storage lives under a volume so uploaded JSONL survives container restarts
# and is not written into the read-only image layer. PROVIDERS_FILE points at
# the committed profiles (spec §8: restart to apply, no hot-reload).
ENV STORAGE_DIR=/data/storage \
    PROVIDERS_FILE=/app/providers.yaml
RUN mkdir -p /data/storage

EXPOSE 8000
VOLUME ["/data"]

# `uv run` re-execs against the baked venv (UV_NO_SYNC=1 → never mutates it at
# runtime). Migrations run on every boot; `alembic upgrade head` is idempotent,
# so a restartup is safe. The `exec` hands PID 1 to uvicorn for clean signals.
CMD ["sh", "-c", "uv run alembic upgrade head && exec uv run uvicorn batch_llm_api.main:app --host 0.0.0.0 --port 8000"]

# Liveness probe (spec: /healthz is the only unauthenticated route). Uses uv's
# venv python via `uv run` so it shares the image's interpreter regardless of
# what the base image exposes on PATH.
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=5 \
    CMD uv run python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).status == 200 else 1)"
