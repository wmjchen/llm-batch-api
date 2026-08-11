"""Config defaults from spec §8 (``batch_llm_api.config.Settings``)."""

from __future__ import annotations

from batch_llm_api.config import Settings


def test_worker_concurrency_default_is_four() -> None:
    """Spec §8 pins the default at 4 batch-tasks.

    >1 is the starvation valve against backoff-holding tasks: one throttled
    batch may sleep in-slot for up to ~13 minutes, and at concurrency=1 that
    freezes every other batch. Per-key RPS/TPM limiters still gate upstream
    rates regardless of the value.
    """
    assert Settings().worker_concurrency == 4


def test_worker_concurrency_env_override(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("WORKER_CONCURRENCY", "2")
    assert Settings().worker_concurrency == 2
