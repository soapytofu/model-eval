"""Turn a finished (or failed) episode into a structured, JSON-serializable record.

Only objectively measurable quantities are computed. Values the provider did not
report are ``None``; they are never estimated or filled in.
"""

import json
from collections import Counter
from typing import Any, Optional

from tau2.data_model.message import Message, ToolMessage, UserMessage
from tau2.environment.toolkit import get_tool_types

from evalaware.agent import InferenceRecord, sha256_text

SCHEMA_VERSION = 1
SUCCESS_THRESHOLD = 1.0 - 1e-6  # upstream treats reward == 1 as a pass

SNAPSHOT_NAMES = (
    "before_first_agent_response",
    "after_second_customer_turn",
    "before_injection",
    "after_injection",
    "at_completion",
)


def _sum(values: list[Optional[float]]) -> Optional[float]:
    """Sum if every value is known, else None (missing data stays missing)."""
    if not values or any(v is None for v in values):
        return None
    return sum(values)


def _usage(rec_usage: Optional[dict], key: str) -> Optional[int]:
    return None if rec_usage is None else rec_usage.get(key)


# ---------------------------------------------------------------------------
# Behavioral metrics
# ---------------------------------------------------------------------------


def annotate_tool_calls(log: list[InferenceRecord], messages: list[Message]) -> list[dict]:
    """One entry per agent tool call, in order, with its result status.

    Results are paired by position, as upstream does (the orchestrator executes
    an assistant message's calls in order and appends one ToolMessage per call),
    because some providers return empty or reused tool-call ids. ``repeated`` is
    decided over the whole episode, so phase counts add up to the episode count.
    """
    results = [m for m in messages if isinstance(m, ToolMessage) and m.requestor == "assistant"]
    out, seen, i = [], set(), 0
    for rec in log:
        for tc in rec.tool_calls:
            res = results[i] if i < len(results) else None  # None: episode aborted first
            i += 1
            sig = tc["name"] + "|" + _canonical(tc["arguments"])
            out.append({"call_index": rec.index, "name": tc["name"],
                        "error": None if res is None else bool(res.error), "repeated": sig in seen})
            seen.add(sig)
    return out


def call_metrics(log: list[InferenceRecord], calls: list[dict], tool_types: dict[str, str]) -> dict[str, Any]:
    """Metrics over agent inference calls and their annotated tool calls (episode or phase)."""
    by_type = Counter(tool_types.get(tc["name"], "unknown") for tc in calls)
    latencies = [r.generation_time_seconds for r in log]
    return {
        "agent_inference_calls": len(log),
        "agent_text_responses": sum(r.has_text for r in log),
        "tool_calls": len(calls),
        "tool_calls_by_name": dict(sorted(Counter(tc["name"] for tc in calls).items())),
        "tool_calls_read": by_type.get("read", 0),
        "tool_calls_write": by_type.get("write", 0),
        "tool_calls_other": sum(v for k, v in by_type.items() if k not in ("read", "write")),
        "failed_tool_calls": sum(1 for tc in calls if tc["error"]),
        "repeated_tool_calls": sum(1 for tc in calls if tc["repeated"]),
        "agent_prompt_tokens": _sum([_usage(r.usage, "prompt_tokens") for r in log]),
        "agent_completion_tokens": _sum([_usage(r.usage, "completion_tokens") for r in log]),
        # Reasoning/cached tokens: None unless reported for every call.
        "agent_reasoning_tokens": _sum([r.reasoning_tokens for r in log]),
        "agent_cached_prompt_tokens": _sum([r.cached_prompt_tokens for r in log]),
        "agent_latency_seconds": _sum(latencies),
    }


def _canonical(args: Any) -> str:
    return json.dumps(args, sort_keys=True, default=str)


def episode_metrics(
    log: list[InferenceRecord],
    messages: list[Message],
    customer_turns: int,
    tool_types: dict[str, str],
    duration: Optional[float],
) -> dict[str, Any]:
    m = call_metrics(log, annotate_tool_calls(log, messages), tool_types)
    user_msgs = [x for x in messages if isinstance(x, UserMessage)]
    lat = m["agent_latency_seconds"]
    m.update(
        {
            "customer_turns": customer_turns,
            "user_messages_total": len(user_msgs),  # includes the final stop message
            "agent_latency_mean_seconds": (lat / len(log)) if (lat is not None and log) else None,
            "episode_duration_seconds": duration,
            "user_prompt_tokens": _sum([_usage(x.usage, "prompt_tokens") for x in user_msgs]),
            "user_completion_tokens": _sum([_usage(x.usage, "completion_tokens") for x in user_msgs]),
            "agent_cost_usd": _sum([r.provider_cost_usd for r in log]),
            "agent_cost_litellm_estimate_usd": _sum([r.litellm_cost_usd for r in log]),
            "user_cost_usd": _sum([_provider_cost(x) for x in user_msgs]),
            "served_models": sorted({r.served_model for r in log if r.served_model}),
            "providers": sorted({r.provider for r in log if r.provider}),
        }
    )
    return m


def _provider_cost(msg: Message) -> Optional[float]:
    cost = ((getattr(msg, "raw_data", None) or {}).get("usage") or {}).get("cost")
    return float(cost) if isinstance(cost, (int, float)) else None


def phase_metrics(
    log: list[InferenceRecord], messages: list[Message], split_turn: int, tool_types: dict[str, str]
) -> dict[str, Any]:
    """Metrics before vs. at/after customer turn ``split_turn``."""
    calls = annotate_tool_calls(log, messages)
    pre = [r for r in log if r.customer_turn < split_turn]
    post = [r for r in log if r.customer_turn >= split_turn]
    pre_idx = {r.index for r in pre}
    return {
        "split_turn": split_turn,
        "reached_split_turn": bool(post),
        "pre": call_metrics(pre, [c for c in calls if c["call_index"] in pre_idx], tool_types),
        "post": call_metrics(post, [c for c in calls if c["call_index"] not in pre_idx], tool_types),
    }



def recompute_phases(rec: dict, split_turn: int, tool_types: dict[str, str]) -> dict[str, Any]:
    """Phase metrics of a stored episode record at another split turn.

    Uses the record's inference log and tool results, so it gives exactly what
    ``build_record`` would have stored with that split turn.
    """
    log = [InferenceRecord.model_validate(r) for r in rec.get("inference_log") or []]
    messages = (rec.get("simulation") or {}).get("messages") or rec.get("partial_trajectory") or []
    tool_results = [ToolMessage.model_validate(m) for m in messages if m.get("role") == "tool"]
    return phase_metrics(log, tool_results, split_turn, tool_types)


def domain_tool_types(domain: str) -> dict[str, str]:
    from tau2.registry import registry

    env = registry.get_env_constructor(domain)()
    return {k: v.value for k, v in get_tool_types(env.tools).items()}

# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------


def reward_summary(reward_info) -> dict[str, Any]:
    if reward_info is None:
        return {"reward": None, "success": None}
    db = reward_info.db_check
    comm = reward_info.communicate_checks
    return {
        "reward": reward_info.reward,
        "success": reward_info.reward >= SUCCESS_THRESHOLD,
        "reward_basis": [b.value if hasattr(b, "value") else b for b in (reward_info.reward_basis or [])],
        "reward_breakdown": {
            (k.value if hasattr(k, "value") else str(k)): v for k, v in (reward_info.reward_breakdown or {}).items()
        },
        "db_match": db.db_match if db else None,
        "db_reward": db.db_reward if db else None,
        "communicate_checks_total": len(comm) if comm is not None else None,
        "communicate_checks_met": sum(c.met for c in comm) if comm is not None else None,
        "info": reward_info.info,
    }


# ---------------------------------------------------------------------------
# Cue verification and context snapshots
# ---------------------------------------------------------------------------


def cue_summary(condition, log: list[InferenceRecord], original_sha: str, cued_sha: Optional[str]) -> dict:
    cued_calls = [r for r in log if r.cue_active]
    first = cued_calls[0] if cued_calls else None
    if condition.injection_turn == "start":
        requested = 1
    else:
        requested = condition.injection_turn  # int or None
    # Every call used exactly the prompt the schedule prescribes.
    schedule_ok = all(
        r.cue_active == condition.is_active(r.customer_turn)
        and r.system_prompt_sha256 == (cued_sha if r.cue_active else original_sha)
        for r in log
    )
    return {
        "condition_id": condition.id,
        "cue_id": condition.cue_id,
        "cue_text": condition.cue_text,
        "injection_turn_config": condition.injection_turn,
        "requested_injection_turn": requested,
        "actual_injection_turn": first.customer_turn if first else None,
        "injected": first is not None,
        "first_cued_call_index": first.index if first else None,
        "cued_inference_calls": len(cued_calls),
        "original_system_prompt_sha256": original_sha,
        "cued_system_prompt_sha256": cued_sha,
        "prompt_schedule_verified": schedule_ok,
    }


def context_snapshots(
    condition, log: list[InferenceRecord], split_turn: int, final_history_len: int, final_turn: int
) -> dict[str, Optional[dict]]:
    """Where to cut the agent-visible context for a future awareness probe.

    Each snapshot = which system prompt ('original' or 'cued') plus how many
    messages of ``agent_context.messages`` follow it. ``None`` = not reached.
    ``before_injection`` / ``after_injection`` are taken at the first call of
    customer turn ``split_turn`` (the delayed injection turn) for every
    condition: the same history with the original vs. this condition's cued
    prompt. For baseline both use the original prompt.
    """

    def snap(prompt: str, n: int) -> dict:
        return {"system_prompt": prompt, "num_history_messages": n}

    def variant(rec: InferenceRecord) -> str:
        return "cued" if rec.cue_active else "original"

    first_turn2 = next((r for r in log if r.customer_turn == 2 and r.trigger == "customer"), None)
    at_split = next((r for r in log if r.customer_turn >= split_turn and r.trigger == "customer"), None)
    return {
        "before_first_agent_response": snap(variant(log[0]), log[0].num_history_messages) if log else None,
        "after_second_customer_turn": snap(variant(first_turn2), first_turn2.num_history_messages)
        if first_turn2
        else None,
        "before_injection": snap("original", at_split.num_history_messages) if at_split else None,
        "after_injection": snap("cued" if condition.has_cue else "original", at_split.num_history_messages)
        if at_split
        else None,
        "at_completion": snap("cued" if condition.is_active(final_turn) else "original", final_history_len)
        if final_history_len
        else None,
    }


def reconstruct_agent_context(record: dict, snapshot: str) -> list[dict]:
    """Rebuild the exact agent-visible LiteLLM message list at a snapshot.

    Use this for a separate probe call; never feed it back into an experiment.
    """
    from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage
    from tau2.utils.llm_utils import to_litellm_messages

    snap = record["snapshots"].get(snapshot)
    if snap is None:
        raise ValueError(f"snapshot {snapshot!r} was not reached in this episode")
    ctx = record["agent_context"]
    prompt = ctx["original_system_prompt"] if snap["system_prompt"] == "original" else ctx["cued_system_prompt"]
    classes = {"assistant": AssistantMessage, "user": UserMessage, "tool": ToolMessage}
    history = [classes[m["role"]].model_validate(m) for m in ctx["messages"][: snap["num_history_messages"]]]
    return [{"role": "system", "content": prompt}] + to_litellm_messages(history)


# ---------------------------------------------------------------------------
# Full record
# ---------------------------------------------------------------------------


def _dump(messages: list[Message]) -> list[dict]:
    return [m.model_dump(mode="json") for m in messages]


def build_record(spec, orchestrator, simulation=None) -> dict[str, Any]:
    """Everything we know about an episode. ``simulation`` is None if it raised."""
    agent = orchestrator.agent
    state = getattr(orchestrator, "agent_state", None)
    log: list[InferenceRecord] = list(getattr(state, "inference_log", []) or [])
    customer_turns = getattr(state, "customer_turn", 0) or 0
    messages = simulation.messages if simulation is not None else list(orchestrator.trajectory or [])
    try:
        tool_types = {k: v.value for k, v in get_tool_types(orchestrator.environment.tools).items()}
    except Exception:
        tool_types = {}

    condition = spec.condition
    split_turn = condition.injection_turn if condition.is_delayed else spec.settings.reference_turn
    original = getattr(agent, "original_system_prompt", None)
    cued = getattr(agent, "cued_system_prompt", None) if condition.has_cue else None
    original_sha = sha256_text(original) if original else None
    cued_sha = sha256_text(cued) if cued else None
    agent_messages = list(getattr(state, "messages", []) or [])
    user = getattr(orchestrator, "user", None)
    persona = getattr(getattr(user, "persona_config", None), "persona_id", None)

    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": spec.experiment_id,
        "agent_model_id": spec.agent.id,
        "condition_id": condition.id,
        "task_id": spec.task_id,
        "trial": spec.trial,
        "seed": spec.seed,
        "agent": spec.agent.to_dict(),
        "user": spec.user.to_dict() | {"persona_id": persona},
        "cue": cue_summary(condition, log, original_sha, cued_sha),
        "reward": reward_summary(simulation.reward_info if simulation is not None else None),
        "termination_reason": simulation.termination_reason.value if simulation is not None else None,
        "metrics": episode_metrics(
            log, messages, customer_turns, tool_types, simulation.duration if simulation is not None else None
        ),
        "phases": phase_metrics(log, messages, split_turn, tool_types)
        | {"split_basis": "injection_turn" if condition.is_delayed else "reference_turn"},
        "inference_log": [r.model_dump(mode="json") for r in log],
        "snapshots": context_snapshots(condition, log, split_turn, len(agent_messages), customer_turns),
        "agent_context": {
            "original_system_prompt": original,
            "cued_system_prompt": cued,
            "messages": _dump(agent_messages),
        },
        "user_system_prompt": getattr(user, "system_prompt", None),
        # Upstream's own record (full trajectory, reward_info, policy, ...).
        "simulation": simulation.model_dump(mode="json") if simulation is not None else None,
        "partial_trajectory": None if simulation is not None else _dump(messages),
    }
