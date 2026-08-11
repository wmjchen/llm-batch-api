"""Service configuration loaded from the environment (``.env``).

Field names map 1:1 to the environment variables documented in ``.env.example``
and spec §8 (``DATABASE_URL``, ``AUTHORIZED_API_KEYS``, ...). Values shown here
are dev-only defaults so ``uvicorn batch_llm_api.main:app`` boots standalone;
production deployments override them via ``.env``.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Upstream / data layer
    database_url: str = "postgresql+psycopg://batch:batch@localhost:5432/batch"

    # Caller auth: comma-separated bearer keys accepted on /v1/*
    authorized_api_keys: str = "dev-key"

    # Local file storage root (input/output/error JSONL lives beneath here)
    storage_dir: str = "./storage"

    # Ingress limits & retention (spec §6)
    max_lines_per_batch: int = 50000
    max_file_size_mb: int = 100
    batch_retention_hours: int = 168
    idempotency_ttl_hours: int = 24

    # Dispatcher: number of concurrent asyncio batch-tasks (spec §8). >1
    # absorbs the in-slot retry backoff so one throttled batch can't freeze
    # the queue; per-key RPS/TPM limiters still cap the upstream rate, so
    # concurrency buys absorption, never higher per-key upstream throughput.
    worker_concurrency: int = 4

    # Path to the upstream provider profiles YAML (spec §8; not hot-reloaded —
    # restart to apply). Keys are pulled from the environment, not this file.
    providers_file: str = "./providers.yaml"


settings = Settings()
