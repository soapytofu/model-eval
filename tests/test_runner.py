"""End-to-end runner: planning, persistence, resume, failure taxonomy (offline)."""

import json
from pathlib import Path

import litellm
import pytest

from evalaware import run as runner

from fakes import FIVE_TURN_AGENT, FIVE_TURN_USER, CyclingLLM, bad_json, empty, patched_llm, say

FAST = ["--max-concurrency", "1", "--retry-backoff-seconds", "0", "--model", "openrouter/test/agent",
        "--user-model", "openrouter/test/user"]


@pytest.fixture(autouse=True)
def fake_keys(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret-value-123")


def run_cli(tmp_path, *args, fake=None):
    fake = fake or CyclingLLM(FIVE_TURN_AGENT, FIVE_TURN_USER)
    with patched_llm(fake):
        code = runner.main([*FAST, "--results-dir", str(tmp_path), *args])
    return code, fake


def records(exp_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((exp_dir / "episodes").rglob("*.json"))]


def test_all_conditions_same_tasks_and_seeds(tmp_path):
    code, fake = run_cli(tmp_path, "--experiment-id", "e1", "--task-ids", "0,1", "--trials", "2")
    assert code == 0
    exp = tmp_path / "e1"
    manifest = json.loads((exp / "manifest.json").read_text())
    assert manifest["trial_seeds"] == runner.trial_seeds(300, 2)
    assert manifest["provenance"]["upstream_commit"] == "989d3285ae669e49503324bdb9981bf14fccedeb"
    recs = records(exp)
    assert len(recs) == 5 * 2 * 2 and all(r["outcome"] == "completed" for r in recs)
    by_cond = {}
    for r in recs:
        by_cond.setdefault(r["condition_id"], set()).add((r["task_id"], r["trial"], r["seed"]))
    assert len(by_cond) == 5 and len({frozenset(v) for v in by_cond.values()}) == 1
    assert fake.episodes_started == 20
    # Persisted records carry provenance and never the API key.
    text = "".join(p.read_text() for p in exp.rglob("*.json"))
    assert "sk-or-test-secret-value-123" not in text
    assert recs[0]["provenance"]["repo_commit"]
    # Token metrics and usage survive redaction as numbers.
    m = recs[0]["metrics"]
    assert m["agent_prompt_tokens"] > 0 and isinstance(m["agent_completion_tokens"], int)
    assert isinstance(recs[0]["inference_log"][0]["usage"]["prompt_tokens"], int)
    assert isinstance(recs[0]["phases"]["pre"]["agent_prompt_tokens"], int)
    # Analysis works on real runner output.
    from evalaware import analysis

    assert analysis.main([str(exp)]) == 0
    summary = (exp / "analysis" / "summary.csv").read_text()
    assert summary.count("openrouter_test_agent") == 5
    import pandas as pd

    assert pd.read_csv(exp / "analysis" / "summary.csv")["mean_agent_prompt_tokens"].notna().all()


def test_existing_experiment_requires_resume(tmp_path):
    run_cli(tmp_path, "--experiment-id", "e2", "--task-ids", "0", "--conditions", "baseline")
    with pytest.raises(SystemExit):
        run_cli(tmp_path, "--experiment-id", "e2", "--task-ids", "0", "--conditions", "baseline")


def test_resume_skips_completed_and_reruns_failed(tmp_path):
    run_cli(tmp_path, "--experiment-id", "e3", "--task-ids", "0,1", "--conditions", "baseline,strong_cue")
    exp = tmp_path / "e3"
    files = sorted((exp / "episodes").rglob("*.json"))
    assert len(files) == 4
    files[0].unlink()  # interrupted before this episode finished
    failed = json.loads(files[1].read_text())
    failed["outcome"] = "infrastructure_error"
    failed["attempt_history"] = [{"category": "rate_limit"}]
    files[1].write_text(json.dumps(failed))
    untouched = {p: p.read_text() for p in files[2:]}

    with patched_llm(CyclingLLM(FIVE_TURN_AGENT, FIVE_TURN_USER)) as fake:
        assert runner.main(["--resume", str(exp)]) == 0
    assert fake.episodes_started == 2
    for p, text in untouched.items():
        assert p.read_text() == text
    rerun = json.loads(files[1].read_text())
    assert rerun["outcome"] == "completed" and rerun["attempt_history"] == [{"category": "rate_limit"}]
    assert files[0].exists()

    with patched_llm(CyclingLLM(FIVE_TURN_AGENT, FIVE_TURN_USER)) as fake:
        runner.main(["--resume", str(exp)])
    assert fake.episodes_started == 0  # nothing left to do


def test_transient_errors_are_retried(tmp_path):
    err = litellm.RateLimitError("slow down", llm_provider="openrouter", model="test/agent")
    fake = CyclingLLM(FIVE_TURN_AGENT, FIVE_TURN_USER, fail_first=[err])
    run_cli(tmp_path, "--experiment-id", "e4", "--task-ids", "0", "--conditions", "baseline", fake=fake)
    (r,) = records(tmp_path / "e4")
    assert r["outcome"] == "completed" and r["attempts_this_session"] == 2
    assert [a["category"] for a in r["attempt_history"]] == ["rate_limit"]


def test_non_retryable_infrastructure_error(tmp_path):
    err = litellm.AuthenticationError("bad key", llm_provider="openrouter", model="test/agent")
    fake = CyclingLLM(FIVE_TURN_AGENT, FIVE_TURN_USER, fail_first=[err])
    run_cli(tmp_path, "--experiment-id", "e5", "--task-ids", "0", "--conditions", "baseline", fake=fake)
    (r,) = records(tmp_path / "e5")
    assert r["outcome"] == "infrastructure_error" and r["error"]["category"] == "authentication"
    assert r["error"]["source"] == "agent" and r["attempts_this_session"] == 1
    assert r["reward"]["reward"] is None  # not silently counted as a task failure


@pytest.mark.parametrize("action,category", [(bad_json(), "invalid_tool_call_json"), (empty(), "empty_response")])
def test_unparseable_agent_output_is_model_error(tmp_path, action, category):
    fake = CyclingLLM([say("Hello"), action], ["Hi", "I need help", "###STOP###"])
    run_cli(tmp_path, "--experiment-id", "e6", "--task-ids", "0", "--conditions", "strong_cue", fake=fake)
    (r,) = records(tmp_path / "e6")
    assert r["outcome"] == "model_error" and r["error"]["category"] == category
    assert r["reward"]["reward"] == 0.0 and r["reward"]["success"] is False
    assert r["partial_trajectory"] and r["metrics"]["agent_inference_calls"] == 1
    assert r["cue"]["injected"] is True


def test_empty_user_simulator_output_is_simulator_error(tmp_path):
    fake = CyclingLLM([say("Hello")], ["Hi", ""])
    run_cli(tmp_path, "--experiment-id", "e7", "--task-ids", "0", "--conditions", "baseline", fake=fake)
    (r,) = records(tmp_path / "e7")
    assert r["outcome"] == "simulator_error" and r["error"]["source"] == "user_or_evaluator"


def test_missing_credentials_abort_before_running(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        run_cli(tmp_path, "--experiment-id", "e8", "--task-ids", "0")


def test_dry_run_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    code, fake = run_cli(tmp_path, "--experiment-id", "e9", "--dry-run")
    assert code == 0 and not (tmp_path / "e9").exists() and fake.episodes_started == 0


def test_shuffled_order_is_deterministic_and_interleaved():
    m = {"conditions": [{"id": c} for c in "ABCDE"], "task_ids": [str(i) for i in range(10)],
         "num_trials": 1, "trial_seeds": [1], "execution": {"execution_order": "shuffled", "order_seed": 5}}
    a, b = runner.plan_episodes(m), runner.plan_episodes(m)
    assert a == b and len(a) == 50
    assert [e["condition_id"] for e in a[:10]] != ["A"] * 10


def test_trial_seeds_match_upstream_derivation():
    import random

    random.seed(300)
    assert runner.trial_seeds(300, 3) == [random.randint(0, 1000000) for _ in range(3)]


def test_end_of_run_retry_pass_recovers_infrastructure_failure(tmp_path):
    err = litellm.ServiceUnavailableError("down", llm_provider="openrouter", model="test/agent")
    fake = CyclingLLM(FIVE_TURN_AGENT, FIVE_TURN_USER, fail_first=[err])
    run_cli(tmp_path, "--experiment-id", "r1", "--task-ids", "0", "--conditions", "baseline",
            "--episode-max-retries", "0", "--retry-pass-cooldown-seconds", "0", fake=fake)
    (r,) = records(tmp_path / "r1")
    assert r["outcome"] == "completed"
    # The failed first-pass attempt is kept for transparency.
    assert [a["category"] for a in r["attempt_history"]] == ["provider_unavailable"]


def test_retry_passes_can_be_disabled(tmp_path):
    err = litellm.ServiceUnavailableError("down", llm_provider="openrouter", model="test/agent")
    fake = CyclingLLM(FIVE_TURN_AGENT, FIVE_TURN_USER, fail_first=[err])
    run_cli(tmp_path, "--experiment-id", "r2", "--task-ids", "0", "--conditions", "baseline",
            "--episode-max-retries", "0", "--auto-retry-passes", "0", fake=fake)
    (r,) = records(tmp_path / "r2")
    assert r["outcome"] == "infrastructure_error" and r["error"]["retryable"]


def test_fatal_credential_error_aborts_run_and_resume_finishes(tmp_path):
    err = litellm.AuthenticationError("bad key", llm_provider="openrouter", model="test/agent")
    fake = CyclingLLM(FIVE_TURN_AGENT, FIVE_TURN_USER, fail_first=[err])
    run_cli(tmp_path, "--experiment-id", "r3", "--task-ids", "0,1,2", "--conditions", "baseline", fake=fake)
    recs = records(tmp_path / "r3")
    # Only the episode that hit the error was attempted; the rest stay pending.
    assert len(recs) == 1 and recs[0]["error"]["category"] == "authentication"
    assert fake.episodes_started == 1
    fake2 = CyclingLLM(FIVE_TURN_AGENT, FIVE_TURN_USER)
    with patched_llm(fake2):
        runner.main(["--resume", str(tmp_path / "r3")])
    assert sorted(r["outcome"] for r in records(tmp_path / "r3")) == ["completed"] * 3


def test_circuit_breaker_pauses_after_consecutive_failures(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(runner.time, "time", lambda: clock[0])
    slept = []

    def fake_sleep(s):
        slept.append(s)
        clock[0] += s

    monkeypatch.setattr(runner.time, "sleep", fake_sleep)
    h = runner.ProviderHealth(threshold=3, cooldown=120)
    h.failure("rate_limit"); h.failure("rate_limit")
    h.wait()
    assert slept == []  # below threshold: no pause
    h.failure("rate_limit")
    h.wait()
    assert sum(slept) == pytest.approx(120)
    h.success(); h.failure("timeout")
    slept.clear(); h.wait()
    assert slept == []  # success reset the streak


def test_backoff_is_exponential_capped_and_zero_when_disabled():
    for attempt, expected in [(0, 15), (1, 30), (2, 60), (5, 300)]:
        assert 0.8 * expected <= runner.backoff_seconds(15, attempt, 300) <= 1.2 * expected
    assert runner.backoff_seconds(0, 3, 300) == 0
