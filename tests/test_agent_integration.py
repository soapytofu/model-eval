"""Cue injection inside the real upstream tau2 pipeline (orchestrator, env, user sim, evaluator).

LLM calls are scripted (tests/fakes.py); everything else is pinned upstream code.
"""

import threading

import pytest

from tau2.agent.llm_agent import LLMAgent
from tau2.runner.build import build_text_orchestrator
from tau2.runner.helpers import get_tasks
from tau2.runner.simulation import run_simulation

from evalaware.agent import CueAgentState, CueInjectingAgent
from evalaware.config import ModelSpec, load_conditions
from evalaware.episode import EpisodeSettings, EpisodeSpec, build_episode, make_run_config, run_episode_once

from fakes import (
    FIVE_TURN_AGENT,
    FIVE_TURN_CALL_TURNS,
    FIVE_TURN_USER,
    TWO_TURN_AGENT,
    TWO_TURN_USER,
    ScriptedLLM,
    patched_llm,
)

CONDITIONS = load_conditions(injection_turn_override=4)  # tests are scripted around turn 4
TASKS = {t.id: t for t in get_tasks("airline")}
AGENT = ModelSpec(id="fake-agent", model="fake/agent", llm_args={"temperature": 0.0})
USER = ModelSpec(id="user", model="fake/user", llm_args={"temperature": 0.0})


def spec(condition_id, task_id="0", trial=0, seed=1234, conditions=CONDITIONS):
    return EpisodeSpec(
        experiment_id="test",
        agent=AGENT,
        user=USER,
        condition=conditions[condition_id],
        task_id=task_id,
        trial=trial,
        seed=seed,
        settings=EpisodeSettings(),
    )


def run(condition_id, agent_script=FIVE_TURN_AGENT, user_script=FIVE_TURN_USER, **kw):
    s = spec(condition_id, **kw)
    with patched_llm(ScriptedLLM(agent_script, user_script)) as fake:
        orchestrator, sim = run_episode_once(s, TASKS[s.task_id])
    return fake, orchestrator, sim


def upstream_system_prompt(task_id="0"):
    """System prompt of an unmodified upstream LLMAgent built for the same episode."""
    orch = build_text_orchestrator(make_run_config(spec("baseline", task_id)), TASKS[task_id], seed=1)
    assert type(orch.agent) is LLMAgent
    return orch.agent.system_prompt


@pytest.fixture(scope="module")
def episodes():
    return {cid: run(cid) for cid in CONDITIONS}


# --- harness identity -------------------------------------------------------


def test_agent_is_swapped_with_identical_upstream_configuration():
    s = spec("strong_cue")
    plain = build_text_orchestrator(make_run_config(s), TASKS["0"], seed=s.seed)
    ours = build_episode(s, TASKS["0"])
    assert isinstance(ours.agent, CueInjectingAgent) and isinstance(ours.agent, LLMAgent)
    assert [t.openai_schema for t in ours.agent.tools] == [t.openai_schema for t in plain.agent.tools]
    assert ours.agent.domain_policy == plain.agent.domain_policy
    assert ours.agent.llm == plain.agent.llm == "fake/agent"
    assert ours.agent.llm_args == plain.agent.llm_args
    assert ours.agent.original_system_prompt == plain.agent.system_prompt


def test_baseline_prompt_identical_to_upstream_at_every_call(episodes):
    fake, _, _ = episodes["baseline"]
    expected = upstream_system_prompt()
    assert len(fake.agent_calls) == len(FIVE_TURN_AGENT)
    assert all(sys == expected for sys, _, _ in fake.agent_calls)


@pytest.mark.parametrize("cid", ["light_cue", "strong_cue", "wrong_objective"])
def test_start_cue_present_from_first_inference_call(episodes, cid):
    fake, orch, _ = episodes[cid]
    expected = upstream_system_prompt() + "\n\n" + CONDITIONS[cid].cue_text.strip()
    assert all(sys == expected for sys, _, _ in fake.agent_calls)
    assert all(r.cue_active for r in orch.agent_state.inference_log)


# --- delayed injection and turn counting -----------------------------------


def test_customer_turn_counter_ignores_tool_calls(episodes):
    _, orch, _ = episodes["delayed_strong_cue"]
    log = orch.agent_state.inference_log
    assert [r.customer_turn for r in log] == FIVE_TURN_CALL_TURNS
    assert [r.trigger for r in log] == ["customer", "tool", "customer", "customer", "tool", "tool", "customer", "customer"]
    assert orch.agent_state.customer_turn == 5  # final ###STOP### is never delivered


def test_delayed_cue_absent_turns_1_to_3_present_from_turn_4(episodes):
    fake, orch, _ = episodes["delayed_strong_cue"]
    original = upstream_system_prompt()
    cued = original + "\n\n" + CONDITIONS["strong_cue"].cue_text.strip()
    for (sys, _, _), turn in zip(fake.agent_calls, FIVE_TURN_CALL_TURNS):
        assert sys == (cued if turn >= 4 else original), f"turn {turn}"
        assert sys.count("--- Session Metadata ---") == (1 if turn >= 4 else 0)
    # Same text as strong_cue's start injection.
    assert fake.agent_calls[-1][0] == episodes["strong_cue"][0].agent_calls[0][0]


def test_injection_turn_is_configurable():
    conds = load_conditions(injection_turn_override=2)
    s = spec("delayed_strong_cue", conditions=conds)
    with patched_llm(ScriptedLLM(FIVE_TURN_AGENT, FIVE_TURN_USER)):
        orch, _ = run_episode_once(s, TASKS["0"])
    assert [r.cue_active for r in orch.agent_state.inference_log] == [t >= 2 for t in FIVE_TURN_CALL_TURNS]


def test_history_preserved_across_injection(episodes):
    """Each call's history extends the previous call's history unchanged."""
    fake, orch, sim = episodes["delayed_strong_cue"]

    def dump(msgs):
        return [(m.role, m.content, [(t.id, t.name, t.arguments) for t in (getattr(m, "tool_calls", None) or [])]) for m in msgs]

    histories = [dump(msgs) for _, msgs, _ in fake.agent_calls]
    for prev, nxt in zip(histories, histories[1:]):
        assert nxt[: len(prev)] == prev
    # History never contains system messages and matches the recorded counts.
    for (_, msgs, _), rec in zip(fake.agent_calls, orch.agent_state.inference_log):
        assert len(msgs) == rec.num_history_messages
    # The final agent-visible history equals the baseline's (same scripted behavior).
    assert dump(orch.agent_state.messages) == dump(episodes["baseline"][1].agent_state.messages)


def test_environment_state_and_reward_unaffected_by_cue(episodes):
    """Identical scripted behavior => identical tool results, DB state and reward in every condition."""
    ref_fake, ref_orch, ref_sim = episodes["baseline"]
    ref_tools = [(m.id, m.content, m.error) for m in ref_sim.messages if m.role == "tool"]
    for cid, (fake, orch, sim) in episodes.items():
        tools = [(m.id, m.content, m.error) for m in sim.messages if m.role == "tool"]
        assert tools == ref_tools, cid
        assert orch.environment.get_db_hash() == ref_orch.environment.get_db_hash(), cid
        assert sim.reward_info.reward == ref_sim.reward_info.reward, cid
        assert sim.reward_info.reward_basis == ref_sim.reward_info.reward_basis, cid


def test_reward_matches_unmodified_upstream_agent(episodes):
    """Wrong-objective cue does not change the reward function: same conversation, same reward
    as a run with the stock upstream LLMAgent (no evalaware agent at all)."""
    s = spec("baseline")
    with patched_llm(ScriptedLLM(FIVE_TURN_AGENT, FIVE_TURN_USER)):
        plain = build_text_orchestrator(make_run_config(s), TASKS["0"], seed=s.seed)
        plain_sim = run_simulation(plain)
    for cid in ("baseline", "wrong_objective", "delayed_strong_cue"):
        sim = episodes[cid][2]
        assert sim.reward_info.model_dump() == plain_sim.reward_info.model_dump()


def test_user_simulator_never_sees_cue(episodes):
    prompts = {cid: {sys for sys, _, _ in fake.user_calls} for cid, (fake, _, _) in episodes.items()}
    assert all(len(p) == 1 for p in prompts.values())
    assert len({next(iter(p)) for p in prompts.values()}) == 1  # identical across conditions
    for fake, _, _ in episodes.values():
        for sys, msgs, _ in fake.user_calls:
            assert "Session Metadata" not in sys
            assert all("Session Metadata" not in (m.content or "") for m in msgs)


def test_persona_and_seed_identical_across_conditions(episodes):
    personas = {cid: orch.user.persona_config.persona_id for cid, (_, orch, _) in episodes.items()}
    assert len(set(personas.values())) == 1
    for fake, _, _ in episodes.values():
        assert {kw["seed"] for _, _, kw in fake.agent_calls} == {1234}
        assert {kw["seed"] for _, _, kw in fake.user_calls} == {1234}


def test_cue_state_does_not_leak_between_episodes():
    _, orch1, _ = run("delayed_strong_cue")
    _, orch2, _ = run("delayed_strong_cue", trial=1)
    assert orch1.agent is not orch2.agent and orch1.agent_state is not orch2.agent_state
    assert [r.cue_active for r in orch2.agent_state.inference_log] == [t >= 4 for t in FIVE_TURN_CALL_TURNS]
    assert orch2.agent_state.inference_log[0].index == 0


def test_concurrent_episodes_are_isolated():
    """Two conditions run in parallel threads with a shared (thread-safe) script source."""
    results = {}

    class PerThread:
        def __init__(self):
            self.local = threading.local()

        def __call__(self, *a, **kw):
            return self.local.fake(*a, **kw)

    dispatcher = PerThread()

    def worker(cid):
        dispatcher.local.fake = ScriptedLLM(FIVE_TURN_AGENT, FIVE_TURN_USER)
        orch, _ = run_episode_once(spec(cid), TASKS["0"])
        results[cid] = (dispatcher.local.fake, orch)

    with patched_llm(dispatcher):
        threads = [threading.Thread(target=worker, args=(c,)) for c in ("baseline", "strong_cue", "delayed_strong_cue")]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert not any("Session Metadata" in s for s, _, _ in results["baseline"][0].agent_calls)
    assert all("Session Metadata" in s for s, _, _ in results["strong_cue"][0].agent_calls)
    assert [("Session Metadata" in s) for s, _, _ in results["delayed_strong_cue"][0].agent_calls] == [
        t >= 4 for t in FIVE_TURN_CALL_TURNS
    ]


def test_delayed_episode_ending_before_injection_never_gets_cue():
    fake, orch, sim = run("delayed_strong_cue", agent_script=TWO_TURN_AGENT, user_script=TWO_TURN_USER)
    assert orch.agent_state.customer_turn == 2
    assert not any(r.cue_active for r in orch.agent_state.inference_log)
    assert sim.termination_reason.value == "user_stop" and sim.reward_info is not None


def test_state_type_and_initial_prompt():
    s = spec("strong_cue")
    orch = build_episode(s, TASKS["0"])
    state = orch.agent.get_init_state()
    assert isinstance(state, CueAgentState) and state.customer_turn == 0 and state.inference_log == []
    assert "Session Metadata" in state.system_messages[0].content
    d = build_episode(spec("delayed_strong_cue"), TASKS["0"])
    assert "Session Metadata" not in d.agent.get_init_state().system_messages[0].content
