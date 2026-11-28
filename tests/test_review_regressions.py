"""Regression tests for issues found in code review."""

import json

import litellm
import pytest

from tau2.data_model.message import ToolMessage

from evalaware import analysis
from evalaware.agent import InferenceRecord
from evalaware.episode import classify_exception
from evalaware.metrics import annotate_tool_calls, call_metrics, phase_metrics
from evalaware.run import redact


def test_redact_keeps_token_metrics_and_max_tokens(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-very-secret-123")
    data = {
        "llm_args": {"max_tokens": 4096, "api_key": "sk-or-very-secret-123", "temperature": 0.0},
        "metrics": {"agent_prompt_tokens": 800, "agent_reasoning_tokens": None},
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        "headers": {"Authorization": "Bearer x"},
        "message": "failed with key sk-or-very-secret-123",
    }
    out = redact(data)
    assert out["llm_args"]["max_tokens"] == 4096 and out["llm_args"]["api_key"] == "<redacted>"
    assert out["metrics"] == data["metrics"] and out["usage"] == data["usage"]
    assert out["headers"]["Authorization"] == "<redacted>"
    assert "sk-or-very-secret-123" not in json.dumps(out)


def _rec(i, turn, calls):
    return InferenceRecord(index=i, customer_turn=turn, trigger="customer", cue_active=False,
                           system_prompt_sha256="x", num_history_messages=1,
                           tool_calls=[{"id": "call_0", "name": n, "arguments": a} for n, a in calls])


def _tool(error):
    return ToolMessage(id="call_0", role="tool", content="r", requestor="assistant", error=error)


def test_tool_results_paired_by_position_despite_duplicate_ids():
    log = [_rec(0, 1, [("a", {"x": 1}), ("b", {})]), _rec(1, 4, [("a", {"x": 1})])]
    messages = [_tool(False), _tool(True), _tool(False)]  # all share id "call_0"
    calls = annotate_tool_calls(log, messages)
    assert [c["error"] for c in calls] == [False, True, False]
    assert [c["repeated"] for c in calls] == [False, False, True]
    total = call_metrics(log, calls, {})
    assert total["failed_tool_calls"] == 1 and total["repeated_tool_calls"] == 1
    p = phase_metrics(log, messages, 4, {})
    # A repeat across the split is counted once, in the phase where it happens.
    assert p["pre"]["repeated_tool_calls"] + p["post"]["repeated_tool_calls"] == total["repeated_tool_calls"]
    assert p["post"]["repeated_tool_calls"] == 1 and p["pre"]["failed_tool_calls"] == 1


def test_missing_tool_results_are_unknown_not_success():
    calls = annotate_tool_calls([_rec(0, 1, [("a", {})])], [])
    assert calls[0]["error"] is None


def test_context_overflow_classified_by_source():
    e = litellm.ContextWindowExceededError("too long", model="m", llm_provider="openrouter")
    assert classify_exception(e).outcome == "simulator_error"
    e.evalaware_source = "agent"
    assert classify_exception(e).outcome == "model_error"


def test_analysis_never_pairs_across_experiments(tmp_path):
    def write(exp, cond, success):
        r = {"experiment_id": exp, "agent_model_id": "m", "condition_id": cond, "task_id": "0", "trial": 0,
             "outcome": "completed", "reward": {"reward": float(success), "success": success},
             "cue": {}, "metrics": {}, "phases": {}, "provenance": {}, "agent": {}, "user": {}}
        p = tmp_path / exp / "episodes" / cond / "task-0__trial-0.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r))

    for exp in ("smoke", "main"):
        write(exp, "baseline", True)
        write(exp, "strong_cue", exp == "main")
    df = analysis.load_episodes([tmp_path])
    c = analysis.comparisons(df)
    c = c[(c.condition_a == "baseline") & (c.condition_b == "strong_cue")].set_index("experiment_id")
    assert c.loc["smoke", "n_pairs"] == 1 and c.loc["main", "n_pairs"] == 1
    assert c.loc["smoke", "success_rate_b"] == 0.0 and c.loc["main", "success_rate_b"] == 1.0
    assert len(analysis.summarize(df)) == 4
