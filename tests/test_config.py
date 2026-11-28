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
