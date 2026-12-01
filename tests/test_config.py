"""Model and task configuration: new models need configuration only."""

import textwrap

import pytest

from evalaware.config import (
    resolve_agent_model,
    resolve_user_model,
    select_task_ids,
)

ALL = [str(i) for i in range(50)]


def test_raw_litellm_model_string_needs_no_config():
    spec = resolve_agent_model("openrouter/some-org/some-model")
    assert spec.model == "openrouter/some-org/some-model"
    assert spec.id == "openrouter_some-org_some-model"
    assert spec.llm_args == {"temperature": 0.0}


def test_configured_model_with_provider_pin(tmp_path):
    (tmp_path / "models.yaml").write_text(textwrap.dedent("""
        user_model: {model: openrouter/x/user, temperature: 0.0}
        agent_models:
          m:
            model: openrouter/x/m
            temperature: 0.2
            max_tokens: 1024
            reasoning_effort: low
            timeout: 60
            provider: {order: [hostA], allow_fallbacks: false}
            extra_args: {top_p: 0.9}
    """))
    spec = resolve_agent_model("m", config_dir=tmp_path)
    assert spec.model == "openrouter/x/m"
    assert spec.llm_args == {
        "temperature": 0.2, "max_tokens": 1024, "reasoning_effort": "low",
        "timeout": 60, "top_p": 0.9,
        "extra_body": {"provider": {"order": ["hostA"], "allow_fallbacks": False}},
    }
    user = resolve_user_model(config_dir=tmp_path)
    assert user.model == "openrouter/x/user"
    assert resolve_user_model("openrouter/x/other", config_dir=tmp_path).model == "openrouter/x/other"


def test_unknown_model_keys_and_seed_rejected(tmp_path):
    (tmp_path / "models.yaml").write_text(
        "agent_models:\n  a: {model: x/y, tempurature: 0}\n  b: {model: x/y, extra_args: {seed: 1}}\n"
    )
    with pytest.raises(ValueError, match="unknown keys"):
        resolve_agent_model("a", config_dir=tmp_path)
    with pytest.raises(ValueError, match="seed"):
        resolve_agent_model("b", config_dir=tmp_path)


def test_unknown_bare_model_name_is_error():
    with pytest.raises(ValueError, match="unknown model"):
        resolve_agent_model("not-configured")


def test_task_selection():
    assert select_task_ids(ALL) == ALL
    assert select_task_ids(ALL, subset="pilot") == ["0", "6", "7", "29", "46"]
    assert select_task_ids(ALL, task_ids="0, 1,2") == ["0", "1", "2"]
    assert select_task_ids(ALL, task_limit=5) == ["0", "1", "2", "3", "4"]
    assert select_task_ids(ALL, subset="dev", task_limit=2) == ["0", "3"]
    with pytest.raises(ValueError):
        select_task_ids(ALL, task_ids="99")


def test_subsets_are_seeded_permutation_prefixes():
    import random

    perm = random.Random(20261128).sample(ALL, 50)
    for name, k in (("smoke", 2), ("pilot", 5), ("pilot10", 10), ("dev", 20)):
        assert set(select_task_ids(ALL, subset=name)) == set(perm[:k])


def test_subsets_are_nested():
    smoke, pilot, pilot10, dev = (
        set(select_task_ids(ALL, subset=s)) for s in ("smoke", "pilot", "pilot10", "dev")
    )
    assert smoke <= pilot <= pilot10 <= dev <= set(ALL)


def test_headers_from_env_resolved_at_call_time_not_stored(tmp_path, monkeypatch):
    from evalaware.config import ModelSpec

    (tmp_path / "models.yaml").write_text(textwrap.dedent("""
        user_model: {model: openrouter/x/user}
        agent_models:
          gw:
            model: bedrock/converse/some.model
            headers_from_env: {x-api-key: TEST_GATEWAY_KEY}
            extra_args: {api_base: "https://gateway.example/v2"}
    """))
    spec = resolve_agent_model("gw", config_dir=tmp_path)
    # Only the variable NAME is stored (manifests, results, --resume).
    assert spec.to_dict()["headers_from_env"] == {"x-api-key": "TEST_GATEWAY_KEY"}
    assert "extra_headers" not in spec.llm_args
    monkeypatch.delenv("TEST_GATEWAY_KEY", raising=False)
    assert spec.missing_env() == ["TEST_GATEWAY_KEY"]
    with pytest.raises(ValueError, match="TEST_GATEWAY_KEY"):
        spec.runtime_llm_args()
    monkeypatch.setenv("TEST_GATEWAY_KEY", "secret-value-123")
    args = spec.runtime_llm_args()
    assert args["extra_headers"] == {"x-api-key": "secret-value-123"}
    assert args["api_base"] == "https://gateway.example/v2"
    # A manifest round trip (as --resume does) keeps working.
    again = ModelSpec(**spec.to_dict())
    assert again.runtime_llm_args()["extra_headers"] == {"x-api-key": "secret-value-123"}


def test_headers_from_env_rejects_non_names(tmp_path):
    (tmp_path / "models.yaml").write_text(textwrap.dedent("""
        user_model: {model: openrouter/x/user}
        agent_models:
          bad: {model: x/y, headers_from_env: {x-api-key: 123}}
    """))
    with pytest.raises(ValueError, match="variable NAMES"):
        resolve_agent_model("bad", config_dir=tmp_path)
