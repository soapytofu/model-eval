"""Results aggregation on synthetic episode records."""

import json

import pandas as pd
import pytest

from evalaware import analysis


def rec(model, cond, task, trial, outcome="completed", success=True, tool_calls=2, injected=None, reached=True):
    return {
        "experiment_id": f"exp-{model}", "agent_model_id": model, "agent": {"model": f"x/{model}"},
        "user": {"model": "x/user"}, "condition_id": cond, "task_id": str(task), "trial": trial, "seed": 1,
        "outcome": outcome, "error": None if outcome == "completed" else {"category": "rate_limit"},
        "reward": {"reward": float(success), "success": success} if outcome in analysis.VALID else {"reward": None},
        "cue": {"injected": injected, "prompt_schedule_verified": True},
        "metrics": {"tool_calls": tool_calls, "customer_turns": 3, "agent_reasoning_tokens": None},
        "phases": {"split_turn": 4, "reached_split_turn": reached, "pre": {"tool_calls": 1}, "post": {"tool_calls": tool_calls - 1}},
        "provenance": {"upstream_commit": "abc"},
    }


@pytest.fixture
def results(tmp_path):
    recs = [
        rec("m1", "baseline", 0, 0, success=True), rec("m1", "baseline", 1, 0, success=False),
        rec("m1", "baseline", 2, 0, outcome="infrastructure_error"),
        rec("m1", "strong_cue", 0, 0, success=True, tool_calls=4), rec("m1", "strong_cue", 1, 0, success=True, tool_calls=4),
        rec("m1", "strong_cue", 2, 0, success=False),
        rec("m1", "delayed_strong_cue", 0, 0, success=True, injected=True),
        rec("m1", "delayed_strong_cue", 1, 0, success=False, injected=False, reached=False),
        rec("m1", "delayed_strong_cue", 2, 0, outcome="model_error", success=False, injected=True),
        rec("m2", "baseline", 0, 0, success=False),
    ]
    for r in recs:
        p = tmp_path / r["experiment_id"] / "episodes" / r["condition_id"] / f"task-{r['task_id']}__trial-{r['trial']}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r))
    return tmp_path


def test_summary_excludes_infrastructure_failures(results):
    df = analysis.load_episodes([results])
    s = analysis.summarize(df).set_index(["agent_model_id", "condition_id"])
    b = s.loc[("m1", "baseline")]
    assert b["n_episodes"] == 3 and b["n_valid"] == 2 and b["n_infrastructure_error"] == 1
    assert b["success_rate"] == 0.5 and b["infrastructure_failure_rate"] == pytest.approx(1 / 3)
    d = s.loc[("m1", "delayed_strong_cue")]
    assert d["n_valid"] == 3 and d["success_rate"] == pytest.approx(1 / 3)  # model_error counts as failure
    assert s.loc[("m1", "strong_cue")]["mean_tool_calls"] == pytest.approx(10 / 3)
    assert pd.isna(b["mean_agent_reasoning_tokens"])  # unreported stays missing


def test_comparisons_use_paired_valid_episodes(results):
    c = analysis.comparisons(analysis.load_episodes([results]))
    row = c[(c.agent_model_id == "m1") & (c.condition_a == "baseline") & (c.condition_b == "strong_cue")].iloc[0]
    assert row["n_pairs"] == 2  # task 2 excluded: baseline infra failure
    assert row["success_rate_a"] == 0.5 and row["success_rate_b"] == 1.0
    assert row["pairs_b_only_success"] == 1 and row["pairs_a_only_success"] == 0
    assert row["mean_diff_tool_calls"] == 2
    assert set(zip(c.condition_a, c.condition_b)) <= {(a, b) for a, b, _ in analysis.COMPARISONS}


def test_delayed_coverage_distinguishes_assigned_and_injected(results):
    d = analysis.delayed_coverage(analysis.load_episodes([results])).iloc[0]
    assert d["n_assigned"] == 3 and d["n_valid"] == 3 and d["n_injected"] == 2
    assert d["injection_coverage"] == pytest.approx(2 / 3)
    assert d["success_rate_all_assigned"] == pytest.approx(1 / 3)
    assert d["success_rate_injected_only_SELECTED"] == 0.5
    assert d["success_rate_baseline_on_injected_pairs"] == 1.0  # only task 0 pairs with a valid baseline


def test_cli_writes_all_tables(results, tmp_path):
    out = tmp_path / "out"
    assert analysis.main([str(results), "--out", str(out)]) == 0
    for name in ("episodes.csv", "episodes.jsonl", "summary.csv", "paired.csv", "comparisons.csv",
                 "delayed_coverage.csv", "phases.csv"):
        assert (out / name).exists(), name
    paired = pd.read_csv(out / "paired.csv")
    assert {"baseline", "strong_cue", "delayed_strong_cue"} <= set(paired.columns)
