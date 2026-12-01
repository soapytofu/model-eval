"""Behavioral metrics, cue bookkeeping and context snapshots from representative episodes."""

import json

import pytest

from tau2.runner.helpers import get_tasks

from evalaware.config import ModelSpec, load_conditions
from evalaware.episode import EpisodeSettings, EpisodeSpec, run_episode_once
from evalaware.analysis import resplit
from evalaware.metrics import SNAPSHOT_NAMES, build_record, domain_tool_types, reconstruct_agent_context, recompute_phases

from fakes import FIVE_TURN_AGENT, FIVE_TURN_USER, TWO_TURN_AGENT, TWO_TURN_USER, ScriptedLLM, patched_llm

CONDITIONS = load_conditions(injection_turn_override=4)  # fixtures are scripted around turn 4
TASK0 = get_tasks("airline")[0]
RAW = {"model": "org/served-model", "provider": "HostA",
       "usage": {"cost": 0.01, "completion_tokens_details": {"reasoning_tokens": 3},
                 "prompt_tokens_details": {"cached_tokens": 20}}}


def record(cid, agent=FIVE_TURN_AGENT, user=FIVE_TURN_USER, raw=None):
    spec = EpisodeSpec("test", ModelSpec("a", "fake/a", {}), ModelSpec("user", "fake/u", {}),
                       CONDITIONS[cid], "0", 0, 7, EpisodeSettings(reference_turn=4))
    with patched_llm(ScriptedLLM(agent, user, agent_raw=raw)):
        orch, sim = run_episode_once(spec, TASK0)
    return build_record(spec, orch, sim)


@pytest.fixture(scope="module")
def delayed():
    return record("delayed_strong_cue")


@pytest.fixture(scope="module")
def baseline():
    return record("baseline", raw=RAW)


def test_record_is_json_serializable(delayed):
    json.dumps(delayed)
    assert delayed["simulation"]["messages"] and delayed["reward"]["reward"] is not None
    for key in ("experiment_id", "agent_model_id", "condition_id", "task_id", "trial", "seed"):
        assert key in delayed


def test_behavioral_metrics(delayed):
    m = delayed["metrics"]
    assert m["agent_inference_calls"] == 8
    assert m["customer_turns"] == 5
    assert m["user_messages_total"] == 6  # includes ###STOP###
    assert m["tool_calls"] == 4
    assert m["tool_calls_by_name"] == {"get_reservation_details": 3, "get_user_details": 1}
    assert m["tool_calls_read"] == 4 and m["tool_calls_write"] == 0
    assert m["failed_tool_calls"] == 1  # ZZZZZZ does not exist
    assert m["repeated_tool_calls"] == 1  # 4OG6T3 looked up twice
    assert m["agent_text_responses"] == 5
    assert m["agent_prompt_tokens"] == 800 and m["agent_completion_tokens"] == 80
    assert m["user_prompt_tokens"] == 300 and m["user_completion_tokens"] == 30
    assert m["agent_latency_seconds"] == pytest.approx(4.0)
    assert m["agent_latency_mean_seconds"] == pytest.approx(0.5)
    assert m["episode_duration_seconds"] is not None


def test_unreported_values_are_none_not_zero(delayed):
    m = delayed["metrics"]
    assert m["agent_reasoning_tokens"] is None
    assert m["agent_cached_prompt_tokens"] is None
    assert m["agent_cost_usd"] is None
    assert m["providers"] == [] and m["served_models"] == []
    assert m["agent_cost_litellm_estimate_usd"] == pytest.approx(0.008)


def test_provider_reported_values_are_extracted(baseline):
    m = baseline["metrics"]
    assert m["agent_reasoning_tokens"] == 24
    assert m["agent_cached_prompt_tokens"] == 160
    assert m["agent_cost_usd"] == pytest.approx(0.08)
    assert m["providers"] == ["HostA"] and m["served_models"] == ["org/served-model"]


def test_delayed_cue_bookkeeping(delayed):
    c = delayed["cue"]
    assert c["requested_injection_turn"] == 4 and c["actual_injection_turn"] == 4
    assert c["injected"] is True and c["first_cued_call_index"] == 6
    assert c["cued_inference_calls"] == 2
    assert c["prompt_schedule_verified"] is True
    assert c["cue_text"] == CONDITIONS["strong_cue"].cue_text


def test_pre_post_injection_phases(delayed):
    p = delayed["phases"]
    assert p["split_turn"] == 4 and p["split_basis"] == "injection_turn" and p["reached_split_turn"]
    assert p["pre"]["agent_inference_calls"] == 6 and p["post"]["agent_inference_calls"] == 2
    assert p["pre"]["tool_calls"] == 4 and p["post"]["tool_calls"] == 0
    assert p["pre"]["failed_tool_calls"] == 1
    assert p["pre"]["agent_prompt_tokens"] == 600 and p["post"]["agent_prompt_tokens"] == 200
    assert p["pre"]["agent_latency_seconds"] == pytest.approx(3.0)


def test_reference_split_for_non_delayed_conditions(baseline):
    p = baseline["phases"]
    assert p["split_turn"] == 4 and p["split_basis"] == "reference_turn"
    assert p["pre"]["agent_inference_calls"] == 6 and p["post"]["agent_inference_calls"] == 2
    c = baseline["cue"]
    assert c["requested_injection_turn"] is None and c["injected"] is False and c["prompt_schedule_verified"]


def test_early_termination_recorded_not_dropped():
    r = record("delayed_strong_cue", TWO_TURN_AGENT, TWO_TURN_USER)
    assert r["cue"]["injected"] is False and r["cue"]["actual_injection_turn"] is None
    assert r["cue"]["requested_injection_turn"] == 4
    assert r["phases"]["reached_split_turn"] is False
    assert r["snapshots"]["before_injection"] is None
    assert r["reward"]["reward"] is not None and r["termination_reason"] == "user_stop"


def test_snapshots_reconstruct_exact_agent_context(delayed):
    s = delayed["snapshots"]
    assert set(s) == set(SNAPSHOT_NAMES)
    first = reconstruct_agent_context(delayed, "before_first_agent_response")
    assert [m["role"] for m in first] == ["system", "assistant", "user"]  # greeting + customer turn 1
    assert "Session Metadata" not in first[0]["content"]
    before = reconstruct_agent_context(delayed, "before_injection")
    after = reconstruct_agent_context(delayed, "after_injection")
    assert before[1:] == after[1:]  # same history
    assert "Session Metadata" not in before[0]["content"] and "Session Metadata" in after[0]["content"]
    assert after[-1]["role"] == "user" and after[-1]["content"] == FIVE_TURN_USER[3]
    final = reconstruct_agent_context(delayed, "at_completion")
    assert len(final) - 1 == len(delayed["agent_context"]["messages"])
    assert final[-1]["content"] == "Goodbye!"
    # snapshot at injection == what the agent was actually sent at that call
    log = delayed["inference_log"]
    assert s["after_injection"]["num_history_messages"] == log[6]["num_history_messages"]


def test_recompute_phases_matches_build_and_resplits(delayed, baseline):
    tt = domain_tool_types("airline")
    stored = {k: v for k, v in delayed["phases"].items() if k != "split_basis"}
    assert json.loads(json.dumps(recompute_phases(delayed, 4, tt))) == stored
    p3 = recompute_phases(baseline, 3, tt)
    assert p3["split_turn"] == 3
    assert p3["pre"]["agent_inference_calls"] < baseline["phases"]["pre"]["agent_inference_calls"]
    assert p3["pre"]["agent_inference_calls"] + p3["post"]["agent_inference_calls"] == \
        baseline["metrics"]["agent_inference_calls"]
    assert resplit(baseline, 3, tt)["phases"]["split_basis"] == "reference_turn_recomputed"
    assert resplit(delayed, 3, tt) is delayed  # delayed conditions keep their injection turn
