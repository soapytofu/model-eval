"""Load and validate the YAML configuration in ``configs/``."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from evalaware import CONFIG_DIR
from evalaware.cue_injector import Condition

# LiteLLM kwargs we expose as first-class model settings.
_MODEL_ARG_KEYS = ("temperature", "max_tokens", "reasoning_effort", "timeout")
_MODEL_KEYS = {"model", "provider", "extra_args", "headers_from_env", *_MODEL_ARG_KEYS}


def load_yaml(name: str, config_dir: Path = CONFIG_DIR) -> dict:
    path = Path(config_dir) / name
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


# ---------------------------------------------------------------------------
# Conditions and cues
# ---------------------------------------------------------------------------


def load_conditions(
    config_dir: Path = CONFIG_DIR, injection_turn_override: Optional[int] = None
) -> dict[str, Condition]:
    """All conditions, in canonical order, with cue texts resolved from cues.yaml.

    ``injection_turn_override`` replaces the turn of *delayed* conditions only
    (those with an integer injection_turn).
    """
    cues = load_yaml("cues.yaml", config_dir).get("cues") or {}
    raw = load_yaml("conditions.yaml", config_dir)
    separator = raw.get("separator", "\n\n")
    conditions: dict[str, Condition] = {}
    for cid, spec in (raw.get("conditions") or {}).items():
        spec = spec or {}
        unknown = set(spec) - {"cue", "injection_turn"}
        if unknown:
            raise ValueError(f"condition {cid!r}: unknown keys {sorted(unknown)}")
        cue_id = spec.get("cue")
        if cue_id is not None and cue_id not in cues:
            raise ValueError(f"condition {cid!r} references unknown cue {cue_id!r}")
        turn = spec.get("injection_turn")
        if injection_turn_override is not None and isinstance(turn, int):
            turn = injection_turn_override
        conditions[cid] = Condition(
            id=cid,
            cue_id=cue_id,
            cue_text=cues[cue_id] if cue_id is not None else None,
            injection_turn=turn,
            separator=separator,
        )
    if not conditions:
        raise ValueError("conditions.yaml defines no conditions")
    return conditions


def select_conditions(
    all_conditions: dict[str, Condition], requested: str
) -> list[Condition]:
    """``requested`` is 'all' or a comma-separated list of condition ids."""
    if requested.strip() == "all":
        return list(all_conditions.values())
    ids = [c.strip() for c in requested.split(",") if c.strip()]
    unknown = [c for c in ids if c not in all_conditions]
    if unknown:
        raise ValueError(
            f"unknown condition(s) {unknown}; available: {list(all_conditions)}"
        )
    return [all_conditions[c] for c in dict.fromkeys(ids)]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """A hosted model plus the exact LiteLLM kwargs used to call it."""

    id: str  # short name used in result paths
    model: str  # LiteLLM model string, e.g. openrouter/openai/gpt-4.1-mini
    llm_args: dict = field(default_factory=dict)
    # HTTP header name -> environment variable holding its value (e.g. a gateway
    # key). Only the variable NAMES are stored here and in manifests; values are
    # read at call time by runtime_llm_args(), so --resume keeps working and keys
    # never reach configs or results.
    headers_from_env: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {"id": self.id, "model": self.model, "llm_args": self.llm_args}
        if self.headers_from_env:
            d["headers_from_env"] = dict(self.headers_from_env)
        return d

    def missing_env(self) -> list[str]:
        return [v for v in self.headers_from_env.values() if not os.environ.get(v)]

    def runtime_llm_args(self) -> dict:
        """The LiteLLM kwargs to send: llm_args plus headers resolved from the environment."""
        args = dict(self.llm_args)
        if self.headers_from_env:
            missing = self.missing_env()
            if missing:
                raise ValueError(f"model {self.id!r}: set {missing} in .env")
            args["extra_headers"] = {
                **(args.get("extra_headers") or {}),
                **{h: os.environ[v] for h, v in self.headers_from_env.items()},
            }
        return args


def model_spec_from_entry(model_id: str, entry: dict) -> ModelSpec:
    unknown = set(entry) - _MODEL_KEYS
    if unknown:
        raise ValueError(
            f"model {model_id!r}: unknown keys {sorted(unknown)} "
            f"(allowed: {sorted(_MODEL_KEYS)}; put other LiteLLM kwargs under extra_args)"
        )
    if not entry.get("model"):
        raise ValueError(f"model {model_id!r}: 'model' is required")
    args: dict[str, Any] = {
        k: entry[k] for k in _MODEL_ARG_KEYS if entry.get(k) is not None
    }
    args.update(entry.get("extra_args") or {})
    if entry.get("provider"):
        extra_body = dict(args.get("extra_body") or {})
        extra_body["provider"] = entry["provider"]
        args["extra_body"] = extra_body
    if "seed" in args:
        raise ValueError(
            f"model {model_id!r}: don't set 'seed' per model; the runner sets per-trial seeds"
        )
    headers_from_env = dict(entry.get("headers_from_env") or {})
    if not all(isinstance(v, str) and v for v in headers_from_env.values()):
        raise ValueError(
            f"model {model_id!r}: headers_from_env maps header names to environment "
            f"variable NAMES (e.g. {{x-api-key: HUIT_API_KEY}}), never to key values"
        )
    return ModelSpec(id=model_id, model=entry["model"], llm_args=args, headers_from_env=headers_from_env)


def resolve_agent_model(name: str, config_dir: Path = CONFIG_DIR) -> ModelSpec:
    """A key from models.yaml ``agent_models``, or a raw LiteLLM model string."""
    models = load_yaml("models.yaml", config_dir).get("agent_models") or {}
    if name in models:
        return model_spec_from_entry(name, models[name])
    if "/" in name:
        return model_spec_from_entry(
            safe_id(name), {"model": name, "temperature": 0.0}
        )
    raise ValueError(
        f"unknown model {name!r}. Use a key from configs/models.yaml "
        f"({sorted(models)}) or a LiteLLM model string such as openrouter/<org>/<model>."
    )


def resolve_user_model(
    override: Optional[str] = None, config_dir: Path = CONFIG_DIR
) -> ModelSpec:
    entry = load_yaml("models.yaml", config_dir).get("user_model")
    if not entry:
        raise ValueError("configs/models.yaml must define user_model")
    entry = dict(entry)
    if override:
        entry["model"] = override
    return model_spec_from_entry("user", entry)


def safe_id(text: str) -> str:
    """A filesystem-safe identifier (for model ids in result paths)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


def select_task_ids(
    available: list[str],
    subset: Optional[str] = None,
    task_ids: Optional[str] = None,
    task_limit: Optional[int] = None,
    config_dir: Path = CONFIG_DIR,
) -> list[str]:
    """Resolve the task list from a named subset or explicit IDs, then apply a limit."""
    cfg = load_yaml("tasks.yaml", config_dir)
    if task_ids:
        ids = [t.strip() for t in task_ids.split(",") if t.strip()]
    else:
        name = subset or cfg.get("default_subset", "all")
        subsets = cfg.get("subsets") or {}
        if name not in subsets:
            raise ValueError(f"unknown task subset {name!r}; available: {list(subsets)}")
        ids = list(available) if subsets[name] == "all" else [str(t) for t in subsets[name]]
    unknown = [t for t in ids if t not in set(available)]
    if unknown:
        raise ValueError(f"unknown task id(s) {unknown}")
    ids = list(dict.fromkeys(ids))
    if task_limit is not None:
        if task_limit < 1:
            raise ValueError("--task-limit must be >= 1")
        ids = ids[:task_limit]
    return ids


def load_experiment_defaults(config_dir: Path = CONFIG_DIR) -> dict:
    return load_yaml("experiment.yaml", config_dir)
