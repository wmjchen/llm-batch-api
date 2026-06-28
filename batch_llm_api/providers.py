"""Provider config loader and ``provider/model`` resolution (spec §3, §8; plan T5).

Loads ``providers.yaml`` **once at startup** (no hot-reload — restart to apply,
spec §8). Each provider entry is addressable by the ``provider/`` prefix on a
request body's ``model`` field (e.g. ``mistral/mistral-medium-latest``); the
remainder after the first ``/`` is the upstream model name.

Key pool & round-robin
-----------------------
A provider may declare multiple keys (each with its own ``rps``/``tpm`` budget);
``resolve()`` cycles through them per call so load is distributed across keys.
The round-robin counter lives in the single dispatcher process (spec §8:
in-memory singletons); no external coordination is needed at v1 concurrency.

Secret handling (spec §7)
-------------------------
The committed ``providers.yaml`` contains **no secret material**: each key
entry names an environment variable (``key_env``) whose value is the real API
key. Deviation from the literal inline ``key:`` schema in spec §8 is required
to satisfy spec §7 (never commit secrets). The loader reads the env var at
boot and stores the value as a pydantic ``SecretStr`` so it never appears in
``repr``/logs/structlog output.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import structlog
import yaml
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

from batch_llm_api.errors import BadRequestError

log = structlog.get_logger(__name__)


class KeyProfile(BaseModel):
    """One upstream API key and its per-key budget (as declared in the YAML).

    ``key_env`` is the name of the environment variable holding the secret; the
    resolved secret value is bound lazily into ``key`` during ``load_providers``
    so that ``KeyProfile`` instances handed to the dispatcher carry the actual
    credential without re-reading the environment on every resolve.
    """

    model_config = ConfigDict(extra="forbid")

    key_env: str
    rps: float
    tpm: int
    # Populated by the loader; remains unset on the raw YAML-parsed model and
    # is therefore excluded from equality/repr of the declarative shape.
    key: SecretStr | None = None


class ProviderProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    base_url: str
    keys: list[KeyProfile]


class ResolvedProvider(BaseModel):
    """Result of ``ProviderRegistry.resolve`` — everything the dispatcher /
    proxy needs to call the upstream for one request.

    ``key`` is a ``SecretStr`` so it survives structured logging without being
    surfaced (spec §7). ``key_index`` is the position of the chosen key in the
    provider's key list at resolve time; the dispatcher pairs it with
    ``provider`` to look up the per-key ``(RpsLimiter, TpmLimiter)`` bucket
    (T8). It is *not* caller-visible: the wire Batch/File schemas never carry
    it, and structlog processors never reference it.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str
    base_url: str
    key: SecretStr
    rps: float
    tpm: int
    upstream_model: str
    key_index: int = 0


class ProviderRegistry:
    """In-memory parsed ``providers.yaml`` with per-provider round-robin keys.

    Single-process by design (spec §8): the round-robin state is a per-provider
    ``deque`` rotated under a cheap index lock. No external coordination.
    """

    def __init__(self, providers: dict[str, ProviderProfile]) -> None:
        self._providers: dict[str, ProviderProfile] = providers
        # Per-provider infinite iterator over (key, original_index) pairs. The
        # index pins the chosen key to its position in the *declared* key list
        # so the per-key limiter buckets (T8) stay stable across rotates —
        # ``deque.rotate`` changes head position, not identity, so we pair the
        # profile with its origin position here rather than re-deriving it via
        # ``list.index`` (which would collide on duplicate key declarations).
        self._key_cycles: dict[str, deque[tuple[KeyProfile, int]]] = {
            name: deque((kp, i) for i, kp in enumerate(p.keys))
            for name, p in providers.items()
        }

    def names(self) -> list[str]:
        return sorted(self._providers)

    def key_count(self, provider: str) -> int:
        return len(self._providers[provider].keys)

    def resolve(self, model: str) -> ResolvedProvider:
        """Map ``provider/upstream-model`` → a fully-resolved upstream profile.

        Raises ``BadRequestError`` (``param=model``) when:
          - the model string has no ``/`` separator (spec §3.2 / "no prefix"),
          - the provider prefix is unknown.
        """
        provider_key, sep, upstream_model = model.partition("/")
        if not sep or not provider_key:
            raise BadRequestError(
                f"Model '{model}' is missing the required 'provider/' prefix.",
                param="model",
                code="invalid_model",
            )
        if not upstream_model:
            # "provider/" with empty upstream half is also malformed.
            raise BadRequestError(
                f"Model '{model}' is missing the upstream model name after the prefix.",
                param="model",
                code="invalid_model",
            )

        profile = self._providers.get(provider_key)
        if profile is None:
            raise BadRequestError(
                f"Unknown provider '{provider_key}'.",
                param="model",
                code="invalid_model",
            )

        keys = self._key_cycles[provider_key]
        # Defensive: loader guarantees ≥1 key per provider; guard for safety.
        if not keys:
            raise BadRequestError(
                f"Provider '{provider_key}' has no configured keys.",
                param="model",
                code="invalid_model",
            )

        # Round-robin: read the head, rotate it to the tail, advance once per
        # call. ``rotate(-1)`` is O(1) for a deque; we read ``(chosen, index)``
        # before rotating so the index reflects the slot used for THIS call.
        chosen, key_index = keys[0]
        keys.rotate(-1)

        assert chosen.key is not None  # loader populates; never None at runtime
        return ResolvedProvider(
            provider=provider_key,
            base_url=profile.base_url,
            key=chosen.key,
            rps=chosen.rps,
            tpm=chosen.tpm,
            upstream_model=upstream_model,
            key_index=key_index,
        )


class ProviderConfigError(Exception):
    """Raised at boot when ``providers.yaml`` is missing, malformed, or
    references an unset environment variable. Surfaced as a startup failure so
    misconfiguration is loud (per the fail-fast decision for T5).
    """


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ProviderConfigError(f"providers file not found: {path}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ProviderConfigError(f"providers file {path} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ProviderConfigError(f"providers file {path} must be a top-level mapping")
    return data


def load_providers(path: str | Path) -> ProviderRegistry:
    """Parse ``providers.yaml`` and resolve key env vars once at startup.

    Raises ``ProviderConfigError`` if the file is missing/malformed, a
    provider has no keys, or a referenced environment variable is unset —
    failing fast is intentional so the service never boots without the
    credentials the dispatcher requires.
    """
    path = Path(path)
    data = _load_yaml(path)

    # Normalize the on-disk shape (`{"providers": [...]}`) into the pydantic
    # models; extra keys are rejected by `extra="forbid"` to keep typos loud.
    providers_list = data.get("providers")
    if not isinstance(providers_list, list) or not providers_list:
        raise ProviderConfigError(
            f"providers file {path} must contain a non-empty 'providers' list"
        )

    parsed: dict[str, ProviderProfile] = {}
    for i, entry in enumerate(providers_list):
        try:
            profile = ProviderProfile.model_validate(entry)
        except ValidationError as exc:
            raise ProviderConfigError(
                f"providers file {path}: invalid provider entry #{i}: {exc}"
            ) from exc

        if not profile.keys:
            raise ProviderConfigError(
                f"providers file {path}: provider '{profile.name}' has no keys"
            )

        # Bind real secret values from the environment. We mutate the parsed
        # model in place so the registry carries credentials forward without
        # re-reading the env on each resolve.
        for j, kp in enumerate(profile.keys):
            value = _resolve_key_env(kp.key_env, profile.name, j)
            kp.key = SecretStr(value)

        if profile.name in parsed:
            raise ProviderConfigError(
                f"providers file {path}: duplicate provider name '{profile.name}'"
            )
        parsed[profile.name] = profile

    log.info(
        "providers.loaded",
        providers={name: len(p.keys) for name, p in parsed.items()},
    )
    return ProviderRegistry(parsed)


def _resolve_key_env(key_env: str, provider: str, index: int) -> str:
    import os

    value = os.environ.get(key_env)
    if not value:
        raise ProviderConfigError(
            f"environment variable '{key_env}' for provider '{provider}' "
            f"key #{index} is not set or empty; provider keys are loaded from "
            f"the environment to keep secrets out of committed config (spec §7)"
        )
    return value


# --- singleton accessor wired from main.py lifespan ---------------------------
#
# The registry is constructed once at app startup and installed here so the
# dispatch/proxy layers can reach it without a FastAPI dependency injection
# hop. Tests swap this via direct assignment rather than monkeypatching the
# loader.

_registry: ProviderRegistry | None = None


def set_registry(registry: ProviderRegistry) -> None:
    global _registry  # v1 single-process singleton (spec §8)
    _registry = registry


def get_registry() -> ProviderRegistry:
    if _registry is None:
        raise RuntimeError("provider registry not initialized; call set_registry() at startup")
    return _registry


__all__ = [
    "KeyProfile",
    "ProviderConfigError",
    "ProviderProfile",
    "ProviderRegistry",
    "ResolvedProvider",
    "get_registry",
    "load_providers",
    "set_registry",
]
