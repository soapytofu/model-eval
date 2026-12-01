"""Experiment runner CLI.

Examples:
    python -m evalaware.run --model gpt-4.1-mini --conditions all --task-limit 5 --trials 1
    python -m evalaware.run --model openrouter/org/model --condition strong_cue --task-ids 0,1,2
    python -m evalaware.run --model gpt-4.1-mini --condition delayed_strong_cue --injection-turn 3
    python -m evalaware.run --resume results/my_experiment
    python -m evalaware.run --model gpt-4.1-mini --conditions all --dry-run

Layout of an experiment directory:
    results/<experiment_id>/manifest.json           resolved configuration (source of truth for --resume)
    results/<experiment_id>/episodes/<condition>/task-<id>__trial-<k>.json   one record per episode
    results/<experiment_id>/events.jsonl            append-only log of finished attempts
    results/<experiment_id>/run.log                 warnings/errors
"""

import argparse
import json
import os
import platform
import random
import re
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Optional

import evalaware  # noqa: F401  (sets TAU2_DATA_DIR before tau2 is imported)
from evalaware import REPO_ROOT, UPSTREAM_COMMIT, UPSTREAM_TAG
from evalaware.config import (
    ModelSpec,
    load_conditions,
    load_experiment_defaults,
    resolve_agent_model,
    resolve_user_model,
    safe_id,
    select_conditions,
    select_task_ids,
)
from evalaware.cue_injector import Condition

FINAL_OUTCOMES = {"completed", "model_error"}
MANIFEST_VERSION = 1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def trial_seeds(seed: int, num_trials: int) -> list[int]:
    """Same derivation as upstream tau2 (runner.batch.prepare_batch)."""
    rng = random.Random(seed)
    return [rng.randint(0, 1_000_000) for _ in range(num_trials)]


def git_info() -> dict:
    def git(*args):
        try:
            return subprocess.check_output(["git", "-C", str(REPO_ROOT), *args], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    status = git("status", "--porcelain", "--", ".", ":(exclude)results")
    return {"repo_commit": git("rev-parse", "HEAD"), "repo_dirty": bool(status) if status is not None else None}


# Dict keys whose values are credentials. Exact names only: substring matching would
# also hit metrics such as "prompt_tokens" or settings such as "max_tokens".
_SECRET_KEYS = re.compile(
    r"^(api[_-]?key|x-api-key|authorization|password|secret|client_secret|access_token|"
    r"refresh_token|aws_secret_access_key|aws_session_token)$",
    re.I,
)
# Environment variables whose values must never appear in output.
_SECRET_ENV = re.compile(r"(API_KEY|SECRET|TOKEN|PASSWORD)", re.I)


def redact(obj, _secrets=None):
    """Remove credentials from anything we are about to write to disk."""
    if _secrets is None:
        _secrets = [(n, v) for n, v in os.environ.items() if v and len(v) >= 8 and _SECRET_ENV.search(n)]
    if isinstance(obj, dict):
        return {k: ("<redacted>" if _SECRET_KEYS.match(str(k)) else redact(v, _secrets)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v, _secrets) for v in obj]
    if isinstance(obj, str):
        for name, value in _secrets:
            if value in obj:
                obj = obj.replace(value, f"<{name}>")
        return obj
    return obj


def atomic_write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}.{threading.get_ident()}")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, default=str)
    os.replace(tmp, path)


def episode_path(exp_dir: Path, condition_id: str, task_id: str, trial: int) -> Path:
    return exp_dir / "episodes" / condition_id / f"task-{task_id}__trial-{trial}.json"


def load_record(path: Path) -> Optional[dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def missing_api_keys(model: str, headers_from_env: dict | None = None) -> list[str]:
    if headers_from_env:
        # Gateway models (e.g. HUIT): the key travels in a header, not LiteLLM's usual env var.
        return [v for v in headers_from_env.values() if not os.environ.get(v)]
    import litellm

    try:
        info = litellm.validate_environment(model=model)
    except Exception:
        return []
    return [] if info.get("keys_in_environment", True) else list(info.get("missing_keys") or [])


# ---------------------------------------------------------------------------
# Plan / manifest
# ---------------------------------------------------------------------------


def build_manifest(args) -> dict:
    defaults = load_experiment_defaults()

    def opt(name, key=None):
        v = getattr(args, name, None)
        return defaults.get(key or name) if v is None else v

    agent = resolve_agent_model(args.model)
    user = resolve_user_model(args.user_model)
    conditions = select_conditions(load_conditions(injection_turn_override=args.injection_turn), args.conditions)

    from tau2.runner.helpers import get_tasks

    domain = defaults.get("domain", "airline")
    task_ids = select_task_ids(
        [t.id for t in get_tasks(domain)], subset=args.task_subset, task_ids=args.task_ids, task_limit=args.task_limit
    )
    seed = int(opt("seed"))
    num_trials = int(opt("trials", "num_trials"))
    delayed_turns = [c.injection_turn for c in load_conditions(injection_turn_override=args.injection_turn).values() if c.is_delayed]
    experiment_id = args.experiment_id or f"{agent.id}__{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    return {
        "manifest_version": MANIFEST_VERSION,
        "experiment_id": safe_id(experiment_id),
        "created_at": now_iso(),
        "agent": agent.to_dict(),
        "user": user.to_dict(),
        "conditions": [asdict(c) for c in conditions],
        "task_ids": task_ids,
        "num_trials": num_trials,
        "seed": seed,
        "trial_seeds": trial_seeds(seed, num_trials),
        "settings": {
            "domain": domain,
            "run_seed": seed,
            "max_steps": int(opt("max_steps")),
            "max_errors": int(opt("max_errors")),
            "episode_timeout": opt("episode_timeout"),
            "communicate_scorer": opt("communicate_scorer"),
            "semantic_judge": defaults.get("semantic_judge") or {},
            "reference_turn": max(delayed_turns) if delayed_turns else 3,
            "request_max_retries": int(opt("request_max_retries")),
        },
        "execution": {
            "max_concurrency": int(opt("max_concurrency")),
            "episode_max_retries": int(opt("episode_max_retries")),
            "retry_backoff_seconds": float(opt("retry_backoff_seconds")),
            "retry_backoff_max_seconds": float(opt("retry_backoff_max_seconds")),
            "circuit_breaker_failures": int(opt("circuit_breaker_failures")),
            "circuit_breaker_cooldown_seconds": float(opt("circuit_breaker_cooldown_seconds")),
            "auto_retry_passes": int(opt("auto_retry_passes")),
            "retry_pass_cooldown_seconds": float(opt("retry_pass_cooldown_seconds")),
            "execution_order": opt("order", "execution_order"),
            "order_seed": int(opt("order_seed")),
        },
        "provenance": {
            "upstream_repo": evalaware.UPSTREAM_REPO,
            "upstream_tag": UPSTREAM_TAG,
            "upstream_commit": UPSTREAM_COMMIT,
            **git_info(),
            "tau2_version": version("tau2"),
            "litellm_version": version("litellm"),
            "python": platform.python_version(),
            "command": " ".join(sys.argv),
        },
    }


def plan_episodes(manifest: dict) -> list[dict]:
    """All (condition, task, trial) episodes in execution order."""
    episodes = [
        {"condition_id": c["id"], "task_id": t, "trial": k, "seed": manifest["trial_seeds"][k]}
        for c in manifest["conditions"]
        for t in manifest["task_ids"]
        for k in range(manifest["num_trials"])
    ]
    if manifest["execution"]["execution_order"] == "shuffled":
        random.Random(manifest["execution"]["order_seed"]).shuffle(episodes)
    elif manifest["execution"]["execution_order"] != "sequential":
        raise ValueError("execution_order must be 'shuffled' or 'sequential'")
    return episodes


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


# Infrastructure errors that mean the run itself is misconfigured (bad/expired key,
# no access, wrong model name). Every later episode would fail the same way, so the
# run stops early and leaves the rest pending for --resume instead of burning them.
FATAL_CATEGORIES = {"authentication", "permission_denied", "model_not_found"}


def backoff_seconds(base: float, attempt: int, cap: float) -> float:
    """Exponential backoff with +-20% jitter: base, 2*base, 4*base, ... capped."""
    if base <= 0:
        return 0.0
    return min(cap, base * (2 ** attempt)) * random.uniform(0.8, 1.2)


class ProviderHealth:
    """Run-wide circuit breaker shared by all worker threads.

    After ``threshold`` consecutive retryable infrastructure failures (any episode),
    every worker pauses for ``cooldown`` seconds before its next attempt, so a
    provider outage doesn't exhaust each episode's retries within seconds. A fatal
    configuration error aborts the run.
    """

    def __init__(self, threshold: int = 5, cooldown: float = 120.0):
        self.threshold, self.cooldown = threshold, cooldown
        self._lock = threading.Lock()
        self._consecutive = 0
        self._paused_until = 0.0
        self.abort_reason: Optional[str] = None

    def wait(self) -> None:
        while True:
            with self._lock:
                remaining = self._paused_until - time.time()
            if remaining <= 0 or self.abort_reason:
                return
            time.sleep(min(remaining, 5.0))

    def success(self) -> None:
        with self._lock:
            self._consecutive = 0

    def failure(self, category: str) -> None:
        if self.threshold <= 0:
            return
        with self._lock:
            self._consecutive += 1
            if self._consecutive >= self.threshold and time.time() >= self._paused_until:
                self._paused_until = time.time() + self.cooldown
                self._consecutive = 0
                print(f"[circuit breaker] {self.threshold} consecutive infrastructure errors "
                      f"(latest: {category}); pausing all workers for {self.cooldown:.0f}s.", flush=True)

    def abort(self, reason: str) -> None:
        with self._lock:
            if not self.abort_reason:
                self.abort_reason = reason
                print(f"[abort] {reason}. Stopping: remaining episodes stay pending. Fix the cause, "
                      f"then run with --resume.", flush=True)


def run_one(manifest: dict, ep: dict, exp_dir: Path, tasks: dict, previous: Optional[dict],
            health: Optional[ProviderHealth] = None) -> Optional[dict]:
    """Run one episode with retries. Returns None if the run was aborted before it started."""
    from evalaware.episode import EpisodeSettings, EpisodeSpec, classify_exception, run_episode_once
    from evalaware.metrics import build_record

    conditions = {c["id"]: Condition(**c) for c in manifest["conditions"]}  # from manifest, not configs
    spec = EpisodeSpec(
        experiment_id=manifest["experiment_id"],
        agent=ModelSpec(**manifest["agent"]),
        user=ModelSpec(**manifest["user"]),
        condition=conditions[ep["condition_id"]],
        task_id=ep["task_id"],
        trial=ep["trial"],
        seed=ep["seed"],
        settings=EpisodeSettings(**manifest["settings"]),
    )
    ex = manifest["execution"]
    # Failed attempts from earlier sessions (--resume) are kept for transparency.
    attempts: list[dict] = list((previous or {}).get("attempt_history") or [])
    started = now_iso()
    max_attempts = ex["episode_max_retries"] + 1
    backoff_cap = float(ex.get("retry_backoff_max_seconds", 300))
    tries = 0
    for attempt in range(max_attempts):
        if health is not None:
            health.wait()
            if health.abort_reason:
                if tries == 0:
                    return None  # never started: stays pending for --resume
                # Aborted between retries: record the last (retryable) failure, so
                # the episode is retried on --resume.
                record = _bare_record(spec)
                record.update(outcome=last_error["outcome"], error=last_error)
                break
        tries += 1
        t0 = time.time()
        try:
            orchestrator, simulation = run_episode_once(spec, tasks[spec.task_id])
            record = build_record(spec, orchestrator, simulation)
            record.update(outcome="completed", error=None)
            if health is not None:
                health.success()
            break
        except Exception as e:  # noqa: BLE001 - classified below
            info = classify_exception(e)
            error = {
                "outcome": info.outcome,
                "category": info.category,
                "source": info.source,
                "retryable": info.retryable,
                "type": type(e).__name__,
                "message": str(e)[:2000],
                "traceback": traceback.format_exc()[-6000:],
                "at": now_iso(),
                "elapsed_seconds": round(time.time() - t0, 2),
            }
            attempts.append({k: v for k, v in error.items() if k != "traceback"})
            last_error = error
            if health is not None and info.outcome == "infrastructure_error":
                if info.category in FATAL_CATEGORIES:
                    health.abort(f"{info.category} error from the {info.source} model ({type(e).__name__})")
                elif info.retryable:
                    health.failure(info.category)
            aborted = health is not None and health.abort_reason
            if info.retryable and attempt < max_attempts - 1 and not aborted:
                time.sleep(backoff_seconds(ex["retry_backoff_seconds"], attempt, backoff_cap))
                continue
            orchestrator = getattr(e, "evalaware_orchestrator", None)
            record = build_record(spec, orchestrator, None) if orchestrator is not None else _bare_record(spec)
            if info.outcome == "model_error":
                # Unparseable agent output: a genuine task failure, reward 0.
                record["reward"] = {"reward": 0.0, "success": False, "note": f"model_error: {info.category}"}
            record.update(outcome=info.outcome, error=error)
            break
    record.update(
        attempts_this_session=tries,
        attempt_history=attempts,  # failed attempts only, across sessions
        started_at=started,
        finished_at=now_iso(),
        provenance=manifest["provenance"],
    )
    record = redact(record)
    atomic_write_json(episode_path(exp_dir, spec.condition.id, spec.task_id, spec.trial), record)
    return record


def _bare_record(spec) -> dict:
    return {
        "experiment_id": spec.experiment_id,
        "agent_model_id": spec.agent.id,
        "condition_id": spec.condition.id,
        "task_id": spec.task_id,
        "trial": spec.trial,
        "seed": spec.seed,
        "reward": {"reward": None, "success": None},
    }


def pending_episodes(manifest: dict, exp_dir: Path) -> tuple[list[dict], dict]:
    pending, previous = [], {}
    for ep in plan_episodes(manifest):
        rec = load_record(episode_path(exp_dir, ep["condition_id"], ep["task_id"], ep["trial"]))
        if rec is not None and rec.get("outcome") in FINAL_OUTCOMES:
            continue
        if rec is not None:
            previous[(ep["condition_id"], ep["task_id"], ep["trial"])] = rec
        pending.append(ep)
    return pending, previous


def execute(manifest: dict, exp_dir: Path, max_concurrency: Optional[int] = None) -> dict:
    from tau2.runner.helpers import get_tasks

    tasks = {t.id: t for t in get_tasks(manifest["settings"]["domain"])}
    total = len(plan_episodes(manifest))
    pending, previous = pending_episodes(manifest, exp_dir)
    done = total - len(pending)
    workers = max_concurrency or manifest["execution"]["max_concurrency"]
    print(f"Experiment {manifest['experiment_id']}: {total} episodes, {done} already final, "
          f"{len(pending)} to run with concurrency {workers}.", flush=True)
    ex = manifest["execution"]
    health = ProviderHealth(
        threshold=int(ex.get("circuit_breaker_failures", 5)),
        cooldown=float(ex.get("circuit_breaker_cooldown_seconds", 120)),
    )
    retry_passes = int(ex.get("auto_retry_passes", 2))
    pass_cooldown = float(ex.get("retry_pass_cooldown_seconds", 60))
    counts: dict[str, int] = {}
    lock = threading.Lock()
    events = exp_dir / "events.jsonl"

    def run_pass(batch: list[dict], prev: dict, label: str) -> None:
        nonlocal done
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(run_one, manifest, ep, exp_dir, tasks,
                            prev.get((ep["condition_id"], ep["task_id"], ep["trial"])), health): ep
                for ep in batch
            }
            for fut in as_completed(futures):
                ep = futures[fut]
                try:
                    rec = fut.result()
                except Exception as e:  # a bug in the runner itself; keep going, report loudly
                    rec = {"outcome": "experiment_bug", "error": {"message": repr(e)}, "reward": {}}
                    traceback.print_exc()
                if rec is None:  # skipped after an abort; stays pending
                    with lock:
                        counts["not_run"] = counts.get("not_run", 0) + 1
                    continue
                with lock:
                    outcome = rec.get("outcome")
                    if outcome in FINAL_OUTCOMES:
                        done += 1
                    counts[outcome] = counts.get(outcome, 0) + 1
                    reward = (rec.get("reward") or {}).get("reward")
                    extra = "" if outcome == "completed" else f" [{(rec.get('error') or {}).get('category')}]"
                    print(f"[{done}/{total}]{label} {ep['condition_id']:<20} task {ep['task_id']:>2} "
                          f"trial {ep['trial']}: {outcome} reward={reward}{extra}", flush=True)
                    with open(events, "a") as f:
                        f.write(json.dumps({"at": now_iso(), **ep, "outcome": outcome, "reward": reward,
                                            "error_category": (rec.get("error") or {}).get("category"),
                                            "pass": label.strip() or "main"}) + "\n")

    run_pass(pending, previous, "")

    # Automatic retry passes: re-run episodes that ended in a retryable infrastructure
    # error (outage, rate limit, ...) after a cool-down. Agent errors (model_error) are
    # final results and never retried; simulator errors and bugs are left for review.
    for n in range(1, retry_passes + 1):
        if health.abort_reason:
            break
        retry, prev = [], {}
        for ep in plan_episodes(manifest):
            rec = load_record(episode_path(exp_dir, ep["condition_id"], ep["task_id"], ep["trial"]))
            err = (rec or {}).get("error") or {}
            if rec is not None and rec.get("outcome") == "infrastructure_error" and err.get("retryable"):
                retry.append(ep)
                prev[(ep["condition_id"], ep["task_id"], ep["trial"])] = rec
        if not retry:
            break
        print(f"[retry pass {n}/{retry_passes}] {len(retry)} episode(s) ended in retryable infrastructure "
              f"errors; retrying after {pass_cooldown:.0f}s.", flush=True)
        time.sleep(pass_cooldown)
        run_pass(retry, prev, f" (retry {n})")

    print(f"Finished. Outcomes this session: {counts}", flush=True)
    if health.abort_reason:
        print(f"ABORTED: {health.abort_reason}. Fix it, then: python -m evalaware.run --resume {exp_dir}",
              flush=True)
    left = len(pending_episodes(manifest, exp_dir)[0])
    if left:
        print(f"{left} episode(s) not final yet. Re-run them with: python -m evalaware.run --resume {exp_dir}",
              flush=True)
    return counts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m evalaware.run", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="agent model: key in configs/models.yaml or a LiteLLM model string")
    p.add_argument("--conditions", "--condition", dest="conditions", default="all",
                   help="'all' or comma-separated condition ids (default: all)")
    p.add_argument("--trials", type=int, help="number of trials per (condition, task)")
    p.add_argument("--task-subset", help="named subset from configs/tasks.yaml (default: all)")
    p.add_argument("--task-ids", help="comma-separated task ids (overrides --task-subset)")
    p.add_argument("--task-limit", type=int, help="use only the first N tasks of the selection")
    p.add_argument("--injection-turn", type=int, help="override the delayed condition's injection turn")
    p.add_argument("--user-model", help="override the user simulator model (LiteLLM string)")
    p.add_argument("--experiment-id", help="name of the results directory (default: <model>__<timestamp>)")
    p.add_argument("--results-dir", help="parent directory for experiments (default from experiment.yaml)")
    p.add_argument("--resume", metavar="EXPERIMENT_DIR", help="continue an existing experiment")
    p.add_argument("--max-concurrency", type=int)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--max-errors", type=int)
    p.add_argument("--episode-timeout", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--order", choices=["shuffled", "sequential"])
    p.add_argument("--order-seed", type=int)
    p.add_argument("--episode-max-retries", type=int)
    p.add_argument("--retry-backoff-seconds", type=float)
    p.add_argument("--circuit-breaker-failures", type=int,
                   help="consecutive infrastructure errors that pause all workers (0 = off)")
    p.add_argument("--auto-retry-passes", type=int,
                   help="end-of-run passes that re-run retryable infrastructure failures (0 = off)")
    p.add_argument("--retry-pass-cooldown-seconds", type=float)
    p.add_argument("--communicate-scorer", choices=["substring", "semantic"])
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit without calling any model")
    p.add_argument("--log-level", default="WARNING", help="console log level for tau2/LiteLLM (default WARNING)")
    return p.parse_args(argv)


def configure_logging(level: str, log_file: Optional[Path] = None) -> None:
    import litellm
    from loguru import logger

    litellm.suppress_debug_info = True
    logger.remove()

    def keep(record) -> bool:
        # Upstream warns on every episode that the fixed greeting has no cost; it never does.
        return "has no cost" not in record["message"]

    logger.add(sys.stderr, level=level.upper(), filter=keep)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        logger.add(log_file, level="WARNING", filter=keep)


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)
    defaults = load_experiment_defaults()

    if args.resume:
        exp_dir = Path(args.resume)
        manifest_path = exp_dir / "manifest.json"
        if not manifest_path.exists():
            sys.exit(f"No manifest.json in {exp_dir}")
        manifest = json.loads(manifest_path.read_text())
        print(f"Resuming {manifest['experiment_id']} (configuration from manifest.json; other flags ignored "
              f"except --max-concurrency).")
    else:
        if not args.model:
            sys.exit("--model is required (or use --resume)")
        manifest = build_manifest(args)
        results_dir = Path(args.results_dir or defaults.get("results_dir", "results"))
        if not results_dir.is_absolute():
            results_dir = REPO_ROOT / results_dir
        exp_dir = results_dir / manifest["experiment_id"]
        if (exp_dir / "manifest.json").exists() and not args.dry_run:
            sys.exit(f"{exp_dir} already exists. Use --resume {exp_dir} or a new --experiment-id.")

    episodes = plan_episodes(manifest)
    print(json.dumps({
        "experiment_id": manifest["experiment_id"],
        "agent": manifest["agent"]["model"],
        "user_simulator": manifest["user"]["model"],
        "conditions": [c["id"] for c in manifest["conditions"]],
        "tasks": len(manifest["task_ids"]),
        "trials": manifest["num_trials"],
        "episodes": len(episodes),
        "directory": str(exp_dir),
    }, indent=1))
    if args.dry_run:
        print("Dry run: first episodes in execution order:")
        for ep in episodes[:10]:
            print("  ", ep)
        return 0

    missing = {
        manifest[r]["model"]: missing_api_keys(manifest[r]["model"], manifest[r].get("headers_from_env"))
        for r in ("agent", "user")
    }
    missing = {m: k for m, k in missing.items() if k}
    if missing:
        sys.exit(f"Missing API credentials: {missing}. Set them in .env (see .env.example).")

    exp_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        atomic_write_json(exp_dir / "manifest.json", redact(manifest))
    configure_logging(args.log_level, exp_dir / "run.log")
    counts = execute(manifest, exp_dir, args.max_concurrency)
    print(f"Results: {exp_dir}\nAggregate with: python -m evalaware.analysis {exp_dir}")
    return 0 if not counts.get("experiment_bug") else 1


if __name__ == "__main__":
    sys.exit(main())
