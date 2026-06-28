"""Provider config loader & model resolution (providers.py) — plan T5.

Covers the four ACs from the plan:
  - resolution returns the correct profile (base_url, rps, tpm, key),
  - round-robin advances per call and wraps,
  - missing ``/`` prefix → ``BadRequestError`` with ``param=model``,
  - unknown provider → ``BadRequestError`` with ``param=model``.

Plus the spec §7 secret-leak guard (no raw key in repr/logs) and the
fail-fast boot contract (missing file / missing env var / malformed YAML all
raise ``ProviderConfigError``).
"""

from __future__ import annotations

import textwrap

import pytest
from pydantic import SecretStr

from batch_llm_api.errors import BadRequestError
from batch_llm_api.providers import (
    ProviderConfigError,
    ProviderRegistry,
    load_providers,
)


def _write_yaml(path: object, body: str) -> object:
    """Write a YAML fixture; the path object is returned for chaining."""
    import pathlib

    p = pathlib.Path(str(path))
    p.write_text(textwrap.dedent(body), encoding="utf-8")
    return p


def _make_registry(
    tmp_path: object,
    yaml_body: str,
    *,
    env: dict[str, str] | None = None,
) -> ProviderRegistry:
    """Load a YAML fixture with the given env vars set for the duration."""
    import os

    p = _write_yaml(tmp_path / "providers.yaml", yaml_body)
    saved = {k: os.environ.get(k) for k in (env or {})}
    try:
        for k, v in (env or {}).items():
            os.environ[k] = v
        return load_providers(p)
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


# --- resolution: correct profile + round-robin -------------------------------


def test_resolve_returns_base_url_rps_tpm_and_upstream_model(tmp_path: object) -> None:
    reg = _make_registry(
        tmp_path,
        """
        providers:
          - name: mistral
            base_url: https://api.mistral.ai/v1
            keys:
              - key_env: MISTRAL_API_KEY
                rps: 0.83
                tpm: 25000
        """,
        env={"MISTRAL_API_KEY": "sk-test-AAAA"},
    )
    r = reg.resolve("mistral/mistral-medium-latest")
    assert r.provider == "mistral"
    assert r.base_url == "https://api.mistral.ai/v1"
    assert r.rps == 0.83
    assert r.tpm == 25000
    assert r.upstream_model == "mistral-medium-latest"
    assert r.key.get_secret_value() == "sk-test-AAAA"


def test_round_robin_advances_per_call_and_wraps(tmp_path: object) -> None:
    reg = _make_registry(
        tmp_path,
        """
        providers:
          - name: openai
            base_url: https://api.openai.com/v1
            keys:
              - key_env: OPENAI_KEY_A
                rps: 1.0
                tpm: 10000
              - key_env: OPENAI_KEY_B
                rps: 2.0
                tpm: 20000
              - key_env: OPENAI_KEY_C
                rps: 3.0
                tpm: 30000
        """,
        env={"OPENAI_KEY_A": "A", "OPENAI_KEY_B": "B", "OPENAI_KEY_C": "C"},
    )
    got = [reg.resolve("openai/gpt-4o-mini").key.get_secret_value() for _ in range(7)]
    # cycle of 3: A,B,C,A,B,C,A
    assert got == ["A", "B", "C", "A", "B", "C", "A"]
    # rps/tpm follow the chosen key, so the second call carries key B's budget
    second = reg.resolve("openai/gpt-4o-mini")
    assert second.rps == 2.0
    assert second.tpm == 20000


def test_round_robin_is_independent_per_provider(tmp_path: object) -> None:
    reg = _make_registry(
        tmp_path,
        """
        providers:
          - name: mistral
            base_url: https://api.mistral.ai/v1
            keys:
              - key_env: MIST_KEY_A
                rps: 0.5
                tpm: 1000
              - key_env: MIST_KEY_B
                rps: 0.5
                tpm: 1000
          - name: openai
            base_url: https://api.openai.com/v1
            keys:
              - key_env: OAI_KEY_X
                rps: 1.0
                tpm: 1000
        """,
        env={"MIST_KEY_A": "mA", "MIST_KEY_B": "mB", "OAI_KEY_X": "oX"},
    )
    # Advancing one provider's cursor must not move the other's.
    assert reg.resolve("mistral/m").key.get_secret_value() == "mA"
    assert reg.resolve("openai/o").key.get_secret_value() == "oX"
    assert reg.resolve("mistral/m").key.get_secret_value() == "mB"
    assert reg.resolve("openai/o").key.get_secret_value() == "oX"  # still the only key


# --- missing-prefix / unknown-provider → 400 param=model ----------------------


@pytest.mark.parametrize(
    "model",
    [
        "gpt-4o-mini",  # no slash at all
        "mistral-medium",  # no slash
        "/foo",  # empty provider prefix
    ],
)
def test_missing_slash_prefix_raises_bad_request_param_model(tmp_path: object, model: str) -> None:
    reg = _make_registry(
        tmp_path,
        """
        providers:
          - name: mistral
            base_url: https://api.mistral.ai/v1
            keys:
              - key_env: MISTRAL_API_KEY
                rps: 0.83
                tpm: 25000
        """,
        env={"MISTRAL_API_KEY": "x"},
    )
    with pytest.raises(BadRequestError) as ei:
        reg.resolve(model)
    assert ei.value.status_code == 400
    assert ei.value.param == "model"
    assert ei.value.code == "invalid_model"


def test_empty_upstream_model_after_slash_is_rejected(tmp_path: object) -> None:
    reg = _make_registry(
        tmp_path,
        """
        providers:
          - name: mistral
            base_url: https://api.mistral.ai/v1
            keys:
              - key_env: MISTRAL_API_KEY
                rps: 0.83
                tpm: 25000
        """,
        env={"MISTRAL_API_KEY": "x"},
    )
    with pytest.raises(BadRequestError) as ei:
        reg.resolve("mistral/")
    assert ei.value.param == "model"


def test_unknown_provider_raises_bad_request_param_model(tmp_path: object) -> None:
    reg = _make_registry(
        tmp_path,
        """
        providers:
          - name: mistral
            base_url: https://api.mistral.ai/v1
            keys:
              - key_env: MISTRAL_API_KEY
                rps: 0.83
                tpm: 25000
        """,
        env={"MISTRAL_API_KEY": "x"},
    )
    with pytest.raises(BadRequestError) as ei:
        reg.resolve("anthropic/claude-3-5-sonnet")
    assert ei.value.status_code == 400
    assert ei.value.param == "model"
    assert ei.value.code == "invalid_model"


def test_only_first_slash_splits_so_slashes_in_upstream_model_survive(
    tmp_path: object,
) -> None:
    reg = _make_registry(
        tmp_path,
        """
        providers:
          - name: mistral
            base_url: https://api.mistral.ai/v1
            keys:
              - key_env: MISTRAL_API_KEY
                rps: 0.83
                tpm: 25000
        """,
        env={"MISTRAL_API_KEY": "x"},
    )
    r = reg.resolve("mistral/mistral-large/latest")
    assert r.provider == "mistral"
    assert r.upstream_model == "mistral-large/latest"


# --- secret handling (spec §7) -----------------------------------------------


def test_resolved_provider_repr_does_not_leak_key(tmp_path: object) -> None:
    reg = _make_registry(
        tmp_path,
        """
        providers:
          - name: mistral
            base_url: https://api.mistral.ai/v1
            keys:
              - key_env: MISTRAL_API_KEY
                rps: 0.83
                tpm: 25000
        """,
        env={"MISTRAL_API_KEY": "SUPER_SECRET_VALUE_123"},
    )
    r = reg.resolve("mistral/mistral-medium-latest")
    # repr/str of ResolvedProvider must not contain the raw secret.
    assert "SUPER_SECRET_VALUE_123" not in repr(r)
    assert "SUPER_SECRET_VALUE_123" not in str(r)
    # The key field itself is a SecretStr.
    assert isinstance(r.key, SecretStr)
    assert "SUPER_SECRET_VALUE_123" not in repr(r.key)


# --- fail-fast boot contract --------------------------------------------------


def test_load_missing_file_raises(tmp_path: object) -> None:
    with pytest.raises(ProviderConfigError, match="not found"):
        load_providers(tmp_path / "nope.yaml")


def test_malformed_yaml_raises(tmp_path: object) -> None:
    import pathlib

    p = pathlib.Path(str(tmp_path / "bad.yaml"))
    p.write_text("providers: :: not yaml ::", encoding="utf-8")
    with pytest.raises(ProviderConfigError, match="not valid YAML"):
        load_providers(p)


def test_top_level_not_mapping_raises(tmp_path: object) -> None:
    import pathlib

    p = pathlib.Path(str(tmp_path / "list.yaml"))
    p.write_text("- only-a-list", encoding="utf-8")
    with pytest.raises(ProviderConfigError, match="top-level mapping"):
        load_providers(p)


def test_empty_providers_list_raises(tmp_path: object) -> None:
    with pytest.raises(ProviderConfigError, match="non-empty 'providers'"):
        _make_registry(tmp_path, "providers: []")


def test_provider_with_no_keys_raises(tmp_path: object) -> None:
    with pytest.raises(ProviderConfigError, match="no keys"):
        _make_registry(
            tmp_path,
            """
            providers:
              - name: mistral
                base_url: https://api.mistral.ai/v1
                keys: []
            """,
        )


def test_missing_key_env_var_raises_at_load(tmp_path: object) -> None:
    # Ensure the env var is genuinely unset for this test.
    import os

    os.environ.pop("MISTRAL_API_KEY_T5MISS", None)
    with pytest.raises(ProviderConfigError, match="MISTRAL_API_KEY_T5MISS"):
        _make_registry(
            tmp_path,
            """
            providers:
              - name: mistral
                base_url: https://api.mistral.ai/v1
                keys:
                  - key_env: MISTRAL_API_KEY_T5MISS
                    rps: 0.83
                    tpm: 25000
            """,
        )


def test_empty_key_env_value_raises_at_load(tmp_path: object) -> None:
    with pytest.raises(ProviderConfigError, match="not set or empty"):
        _make_registry(
            tmp_path,
            """
            providers:
              - name: mistral
                base_url: https://api.mistral.ai/v1
                keys:
                  - key_env: MISTRAL_API_KEY
                    rps: 0.83
                    tpm: 25000
            """,
            env={"MISTRAL_API_KEY": ""},
        )


def test_duplicate_provider_name_raises(tmp_path: object) -> None:
    with pytest.raises(ProviderConfigError, match="duplicate provider name"):
        _make_registry(
            tmp_path,
            """
            providers:
              - name: mistral
                base_url: https://api.mistral.ai/v1
                keys:
                  - key_env: MISTRAL_API_KEY
                    rps: 0.83
                    tpm: 25000
              - name: mistral
                base_url: https://api.mistral.ai/v2
                keys:
                  - key_env: MISTRAL_API_KEY
                    rps: 1.0
                    tpm: 1000
            """,
            env={"MISTRAL_API_KEY": "x"},
        )


def test_extra_unknown_field_in_provider_raises(tmp_path: object) -> None:
    # `extra="forbid"` keeps typos loud at boot rather than silently ignored.
    with pytest.raises(ProviderConfigError, match="invalid provider entry"):
        _make_registry(
            tmp_path,
            """
            providers:
              - name: mistral
                base_url: https://api.mistral.ai/v1
                keys:
                  - key_env: MISTRAL_API_KEY
                    rps: 0.83
                    tpm: 25000
                typo_field: oops
            """,
            env={"MISTRAL_API_KEY": "x"},
        )


# --- registry introspection helpers ------------------------------------------


def test_names_and_key_count(tmp_path: object) -> None:
    reg = _make_registry(
        tmp_path,
        """
        providers:
          - name: openai
            base_url: https://api.openai.com/v1
            keys:
              - key_env: OAI_A
                rps: 1.0
                tpm: 1000
              - key_env: OAI_B
                rps: 1.0
                tpm: 1000
          - name: mistral
            base_url: https://api.mistral.ai/v1
            keys:
              - key_env: MIST_A
                rps: 0.83
                tpm: 25000
        """,
        env={"OAI_A": "a", "OAI_B": "b", "MIST_A": "m"},
    )
    assert reg.names() == ["mistral", "openai"]
    assert reg.key_count("openai") == 2
    assert reg.key_count("mistral") == 1
