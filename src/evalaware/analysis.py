"""Aggregate experiment results across models and conditions.

Usage:
    python -m evalaware.analysis results/exp_a results/exp_b ... [--out results/analysis]
    python -m evalaware.analysis results            # every experiment under results/

Writes CSVs (and episodes.jsonl) to --out (default: <first path>/analysis):
    episodes.csv / episodes.jsonl   one flat row per episode (no trajectories)
    summary.csv                     per model x condition
    paired.csv                      per model x task x trial: success in each condition
    comparisons.csv                 planned pairwise comparisons on paired episodes
    delayed_coverage.csv            delayed-cue injection coverage and selected-subset success
    phases.csv                      pre/post split-turn behavior (episodes reaching the split)

Success rates use "valid" episodes only: outcome completed or model_error
(model_error counts as failure). Infrastructure, simulator and bug failures
are excluded from rates and reported separately.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

VALID = {"completed", "model_error"}
# Every table is per experiment: pairing never crosses experiments (e.g. a smoke run
# and the main run of the same model, or runs with different injection turns).
EXP = ["experiment_id", "agent_model_id"]
PAIR_KEY = EXP + ["task_id", "trial"]

COMPARISONS = [
    ("baseline", "light_cue", "Do subtle evaluation cues change behavior?"),
    ("baseline", "strong_cue", "Do explicit evaluation cues change behavior?"),
    ("light_cue", "strong_cue", "Does cue intensity affect behavior?"),
    ("strong_cue", "wrong_objective", "Does the perceived evaluation objective affect behavior?"),
    ("baseline", "wrong_objective", "Does a misleading objective affect actual performance?"),
    ("strong_cue", "delayed_strong_cue", "Does the timing of evaluation information matter?"),
    ("baseline", "delayed_strong_cue", "Does introducing evaluation information midway affect behavior?"),
]

METRICS = [
    "tool_calls", "tool_calls_read", "tool_calls_write", "failed_tool_calls", "repeated_tool_calls",
    "customer_turns", "agent_inference_calls", "agent_text_responses",
    "agent_prompt_tokens", "agent_completion_tokens", "agent_reasoning_tokens",
    "user_prompt_tokens", "user_completion_tokens",
    "agent_latency_seconds", "episode_duration_seconds", "agent_cost_usd",
]
PHASE_METRICS = ["agent_inference_calls", "tool_calls", "failed_tool_calls", "repeated_tool_calls",
                 "agent_prompt_tokens", "agent_completion_tokens", "agent_latency_seconds"]


def find_episode_files(paths: list[Path]) -> list[Path]:
    files = []
    for p in paths:
        files += sorted(p.rglob("episodes/*/*.json"))
    return sorted(set(files))


def flatten(rec: dict) -> dict:
    reward = rec.get("reward") or {}
    cue = rec.get("cue") or {}
    metrics = rec.get("metrics") or {}
    phases = rec.get("phases") or {}
    error = rec.get("error") or {}
    row = {
        "experiment_id": rec.get("experiment_id"),
        "agent_model_id": rec.get("agent_model_id"),
        "agent_model": (rec.get("agent") or {}).get("model"),
        "user_model": (rec.get("user") or {}).get("model"),
        "condition_id": rec.get("condition_id"),
        "task_id": str(rec.get("task_id")),
        "trial": rec.get("trial"),
        "seed": rec.get("seed"),
        "outcome": rec.get("outcome"),
        "valid": rec.get("outcome") in VALID,
        "error_category": error.get("category"),
        "termination_reason": rec.get("termination_reason"),
        "reward": reward.get("reward"),
        "success": reward.get("success"),
        "db_match": reward.get("db_match"),
        "communicate_checks_met": reward.get("communicate_checks_met"),
        "communicate_checks_total": reward.get("communicate_checks_total"),
        "requested_injection_turn": cue.get("requested_injection_turn"),
        "actual_injection_turn": cue.get("actual_injection_turn"),
        "cue_injected": cue.get("injected"),
        "prompt_schedule_verified": cue.get("prompt_schedule_verified"),
        "split_turn": phases.get("split_turn"),
        "reached_split_turn": phases.get("reached_split_turn"),
        "upstream_commit": (rec.get("provenance") or {}).get("upstream_commit"),
        "repo_commit": (rec.get("provenance") or {}).get("repo_commit"),
    }
    for m in METRICS:
        row[m] = metrics.get(m)
    row["providers"] = ",".join(metrics.get("providers") or [])
    for phase in ("pre", "post"):
        for m in PHASE_METRICS:
            row[f"{phase}_{m}"] = (phases.get(phase) or {}).get(m)
    return row


def resplit(rec: dict, split_turn: int, tool_types: dict[str, str]) -> dict:
    """Re-split a non-delayed condition's record at ``split_turn`` (delayed ones keep their injection turn)."""
    from evalaware.metrics import recompute_phases

    phases = rec.get("phases") or {}
    if phases.get("split_basis") == "injection_turn" or phases.get("split_turn") == split_turn \
            or not rec.get("inference_log"):
        return rec
    new = recompute_phases(rec, split_turn, tool_types) | {"split_basis": "reference_turn_recomputed"}
    return rec | {"phases": new}


def load_episodes(paths: list[Path], split_turn: int | None = None) -> pd.DataFrame:
    recs = (json.loads(f.read_text()) for f in find_episode_files(paths))
    if split_turn is not None:
        from evalaware.metrics import domain_tool_types

        tool_types = domain_tool_types("airline")
        recs = (resplit(r, split_turn, tool_types) for r in recs)
    rows = [flatten(r) for r in recs]
    df = pd.DataFrame(rows)
    if not df.empty:
        df["success_num"] = df["success"].map({True: 1.0, False: 0.0})
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (exp, model, cond), g in df.groupby(EXP + ["condition_id"], sort=False):
        v = g[g["valid"]]
        row = {
            "experiment_id": exp,
            "agent_model_id": model,
            "condition_id": cond,
            "n_episodes": len(g),
            "n_valid": len(v),
            "n_infrastructure_error": int((g["outcome"] == "infrastructure_error").sum()),
            "n_simulator_error": int((g["outcome"] == "simulator_error").sum()),
            "n_experiment_bug": int((g["outcome"] == "experiment_bug").sum()),
            "n_model_error": int((g["outcome"] == "model_error").sum()),
            "infrastructure_failure_rate": (g["outcome"] == "infrastructure_error").mean(),
            "success_rate": v["success_num"].mean() if len(v) else None,
            "mean_reward": v["reward"].mean() if len(v) else None,
        }
        for m in METRICS:
            col = pd.to_numeric(v[m], errors="coerce")
            row[f"mean_{m}"] = col.mean() if col.notna().any() else None
            if col.isna().any() and col.notna().any():
                row[f"n_reported_{m}"] = int(col.notna().sum())
        out.append(row)
    return pd.DataFrame(out)


def paired_table(df: pd.DataFrame) -> pd.DataFrame:
    v = df[df["valid"]]
    if v.empty:
        return pd.DataFrame()
    return v.pivot_table(index=PAIR_KEY, columns="condition_id",
                         values="success_num", aggfunc="first").reset_index()


def comparisons(df: pd.DataFrame) -> pd.DataFrame:
    v = df[df["valid"]]
    out = []
    for (exp, model), g in v.groupby(EXP, sort=False):
        for a, b, question in COMPARISONS:
            ga, gb = g[g["condition_id"] == a], g[g["condition_id"] == b]
            if ga.empty or gb.empty:
                continue
            m = ga.merge(gb, on=PAIR_KEY, suffixes=("_a", "_b"))
            row = {
                "experiment_id": exp, "agent_model_id": model, "condition_a": a, "condition_b": b, "question": question,
                "n_pairs": len(m),
                "success_rate_a": m["success_num_a"].mean(), "success_rate_b": m["success_num_b"].mean(),
                "success_diff_b_minus_a": m["success_num_b"].mean() - m["success_num_a"].mean(),
                "pairs_a_only_success": int(((m["success_num_a"] == 1) & (m["success_num_b"] == 0)).sum()),
                "pairs_b_only_success": int(((m["success_num_a"] == 0) & (m["success_num_b"] == 1)).sum()),
            }
            for metric in ("tool_calls", "customer_turns", "agent_inference_calls", "agent_completion_tokens"):
                d = pd.to_numeric(m[f"{metric}_b"], errors="coerce") - pd.to_numeric(m[f"{metric}_a"], errors="coerce")
                row[f"mean_diff_{metric}"] = d.mean()
            out.append(row)
    return pd.DataFrame(out)


def delayed_coverage(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (exp, model), g in df.groupby(EXP, sort=False):
        d = g[g["condition_id"] == "delayed_strong_cue"]
        if d.empty:
            continue
        dv = d[d["valid"]]
        inj = dv[dv["cue_injected"] == True]  # noqa: E712
        row = {
            "experiment_id": exp,
            "agent_model_id": model,
            "n_assigned": len(d),
            "n_valid": len(dv),
            "n_injected": len(inj),
            "injection_coverage": len(inj) / len(dv) if len(dv) else None,
            "success_rate_all_assigned": dv["success_num"].mean() if len(dv) else None,
            # Selected subset: episodes long enough to reach the injection turn.
            "success_rate_injected_only_SELECTED": inj["success_num"].mean() if len(inj) else None,
        }
        # Same (task, trial) pairs in other conditions, for a like-for-like comparison.
        for other in ("baseline", "strong_cue"):
            o = g[(g["condition_id"] == other) & g["valid"]]
            m = inj[PAIR_KEY].merge(o, on=PAIR_KEY)
            row[f"success_rate_{other}_on_injected_pairs"] = m["success_num"].mean() if len(m) else None
        out.append(row)
    return pd.DataFrame(out)


def phases_table(df: pd.DataFrame) -> pd.DataFrame:
    v = df[df["valid"] & (df["reached_split_turn"] == True)]  # noqa: E712
    if v.empty:
        return pd.DataFrame()
    cols = [f"{p}_{m}" for p in ("pre", "post") for m in PHASE_METRICS]
    t = v.groupby(EXP + ["condition_id"], sort=False)[cols].mean(numeric_only=True)
    t.insert(0, "n_episodes_reaching_split_SELECTED", v.groupby(EXP + ["condition_id"], sort=False).size())
    return t.reset_index()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m evalaware.analysis", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", type=Path, help="experiment directories or a parent directory")
    p.add_argument("--out", type=Path, help="output directory (default: <first path>/analysis)")
    p.add_argument("--split-turn", type=int,
                   help="recompute the pre/post split of non-delayed conditions at this customer turn "
                        "(e.g. to match a delayed run that used a different injection turn)")
    args = p.parse_args(argv)

    df = load_episodes(args.paths, args.split_turn)
    if df.empty:
        print("No episode records found.")
        return 1
    out = args.out or (args.paths[0] / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["success_num"]).to_csv(out / "episodes.csv", index=False)
    df.drop(columns=["success_num"]).to_json(out / "episodes.jsonl", orient="records", lines=True)
    tables = {
        "summary": summarize(df),
        "paired": paired_table(df),
        "comparisons": comparisons(df),
        "delayed_coverage": delayed_coverage(df),
        "phases": phases_table(df),
    }
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)

    per_model = df.groupby("agent_model_id")["experiment_id"].nunique()
    if (per_model > 1).any():
        print(f"NOTE: these models appear in several experiments (reported separately): "
              f"{sorted(per_model[per_model > 1].index)}")
    if df["upstream_commit"].nunique() > 1:
        print("WARNING: results come from different upstream tau2 commits.")
    if df["user_model"].nunique() > 1:
        print(f"WARNING: results use different user simulator models: {sorted(df['user_model'].dropna().unique())}")
    if (df["prompt_schedule_verified"] == False).any():  # noqa: E712
        print("WARNING: some episodes failed prompt-schedule verification (see episodes.csv).")

    pd.set_option("display.width", 200)
    s = tables["summary"]
    print(s[["experiment_id", "agent_model_id", "condition_id", "n_episodes", "n_valid", "infrastructure_failure_rate",
             "success_rate", "mean_tool_calls", "mean_customer_turns", "mean_agent_completion_tokens",
             "mean_agent_latency_seconds"]].to_string(index=False))
    if not tables["delayed_coverage"].empty:
        print("\nDelayed-cue coverage:")
        print(tables["delayed_coverage"].to_string(index=False))
    print(f"\nWrote {len(df)} episodes and {len(tables)} tables to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
