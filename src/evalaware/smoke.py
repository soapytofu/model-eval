"""Check that a hosted model works with the tau2 airline harness before a full run.

Usage:
    python -m evalaware.smoke --model gpt-4.1-mini
    python -m evalaware.smoke --model openrouter/org/model --episode   # + one full live episode

Checks, using the exact upstream system prompt, airline tools and LLM call path:
  1. credentials are present;
  2. the model accepts system prompt + history + tool definitions;
  3. it emits a valid tool call for a request that requires one;
  4. it accepts the tool result and continues;
  5. it produces a customer-facing text reply.
With --episode it then runs one complete baseline episode (with the configured
user simulator) and prints the reward and metrics.

Exit code 0 = compatible. A technical incompatibility (API/parameter/tool-call
format errors) is reported as such. It is not a benchmark failure. Poor task
performance is NOT incompatibility.
Costs: a few requests (plus one episode with --episode).
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import evalaware  # noqa: F401
from evalaware import REPO_ROOT
from evalaware.agent import response_details
from evalaware.config import load_conditions, resolve_agent_model, resolve_user_model
from evalaware.run import configure_logging, missing_api_keys, redact

PROBE = "Hi, my user id is raj_sanchez_7340. Can you pull up my profile and tell me my membership level?"


def _print(ok, label, detail=""):
    mark = {True: "PASS", False: "FAIL", None: "WARN"}[ok]
    print(f"[{mark}] {label}" + (f" — {detail}" if detail else ""), flush=True)


def tool_round_trip(agent_spec, user_spec) -> bool:
    from tau2.data_model.message import AssistantMessage, SystemMessage, UserMessage
    from tau2.runner.helpers import get_tasks
    from tau2.utils.llm_utils import generate

    from evalaware.episode import EpisodeSettings, EpisodeSpec, build_episode, classify_exception

    task = get_tasks("airline")[0]
    spec = EpisodeSpec("smoke", agent_spec, user_spec, load_conditions()["baseline"], task.id, 0, 0, EpisodeSettings())
    orch = build_episode(spec, task)
    agent, env = orch.agent, orch.environment
    messages = [
        SystemMessage(role="system", content=agent.original_system_prompt),
        AssistantMessage(role="assistant", content="Hi! How can I help you today?"),
        UserMessage(role="user", content=PROBE),
    ]
    args = dict(agent.llm_args, seed=0)
    tool_names = {t.name for t in agent.tools}
    saw_tool_call = False
    for step in range(4):
        t0 = time.time()
        try:
            reply = generate(model=agent.llm, tools=agent.tools, messages=messages, call_name="agent_response", **args)
        except Exception as e:  # noqa: BLE001
            info = classify_exception(e)
            kind = "INCOMPATIBLE / misconfigured" if info.outcome == "infrastructure_error" else "model output error"
            _print(False, f"inference call {step + 1}", f"{kind}: {info.category}: {type(e).__name__}: {str(e)[:300]}")
            return False
        d = response_details(reply.raw_data)
        _print(True, f"inference call {step + 1}",
               f"{time.time() - t0:.1f}s, usage={reply.usage}, served_model={d['served_model']}, "
               f"provider={d['provider']}, reasoning_tokens={d['reasoning_tokens']}, cost_reported={d['provider_cost_usd']}")
        if step == 0:
            _print(True, "accepts system prompt + history + tool definitions")
        if reply.tool_calls:
            bad = [tc.name for tc in reply.tool_calls if tc.name not in tool_names]
            if bad:
                _print(False, "valid tool call", f"unknown tool(s) {bad}")
                return False
            _print(True, "valid tool call", ", ".join(f"{tc.name}({json.dumps(tc.arguments)})" for tc in reply.tool_calls))
            saw_tool_call = True
            messages.append(reply)
            for tc in reply.tool_calls:
                result = env.get_response(tc)
                messages.append(result)
                _print(True, "tool result returned to model", f"error={result.error}, {len(result.content or '')} chars")
            continue
        if not (reply.content and reply.content.strip()):
            _print(False, "customer-facing reply", "empty response (no text, no tool call)")
            return False
        if not saw_tool_call:
            _print(None, "valid tool call", "model answered without calling a tool on this probe "
                   "(API works; check behavior in the --episode run)")
        _print(True, "customer-facing reply", repr(reply.content[:200]))
        return saw_tool_call
    _print(False, "customer-facing reply", "no text reply after 4 calls")
    return False


def full_episode(agent_spec, user_spec) -> bool:
    from tau2.runner.helpers import get_tasks

    from evalaware.episode import EpisodeSettings, EpisodeSpec, classify_exception, run_episode_once
    from evalaware.metrics import build_record
    from evalaware.run import atomic_write_json

    task = {t.id: t for t in get_tasks("airline")}["7"]
    spec = EpisodeSpec("smoke", agent_spec, user_spec, load_conditions()["baseline"], task.id, 0, 0, EpisodeSettings())
    print(f"Running one full baseline episode (task {task.id}) with user simulator {user_spec.model} ...", flush=True)
    try:
        orch, sim = run_episode_once(spec, task)
    except Exception as e:  # noqa: BLE001
        info = classify_exception(e)
        _print(False, "full episode", f"{info.outcome}/{info.category} (source: {info.source}): {str(e)[:300]}")
        return False
    rec = redact(build_record(spec, orch, sim))
    out = REPO_ROOT / "results" / "_smoke" / f"{agent_spec.id}__{datetime.now():%Y%m%d-%H%M%S}.json"
    atomic_write_json(out, rec)
    m = rec["metrics"]
    _print(True, "full episode",
           f"termination={rec['termination_reason']}, reward={rec['reward']['reward']}, "
           f"customer_turns={m['customer_turns']}, tool_calls={m['tool_calls']}, "
           f"failed_tool_calls={m['failed_tool_calls']}, agent_tokens={m['agent_prompt_tokens']}/{m['agent_completion_tokens']}")
    print(f"Record saved to {out}")
    print("(Reward reflects task performance, not compatibility.)")
    return True


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m evalaware.smoke", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="key in configs/models.yaml or LiteLLM model string")
    p.add_argument("--user-model", help="override the user simulator model")
    p.add_argument("--episode", action="store_true", help="also run one full live episode")
    args = p.parse_args(argv)
    configure_logging("ERROR")

    agent = resolve_agent_model(args.model)
    user = resolve_user_model(args.user_model)
    print(f"Agent model: {agent.model}  args={agent.llm_args}")
    needed = [agent] + ([user] if args.episode else [])
    missing = {s.model: k for s in needed if (k := missing_api_keys(s.model, s.headers_from_env))}
    if missing:
        _print(False, "credentials", f"missing {missing}; set them in .env")
        return 1
    _print(True, "credentials present")

    ok = tool_round_trip(agent, user)
    if ok and args.episode:
        ok = full_episode(agent, user)
    print("\nRESULT:", "COMPATIBLE" if ok else "NOT VERIFIED — see messages above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
