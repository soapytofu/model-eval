"""Build and run one experimental episode through the upstream tau2 pipeline.

An episode = (experiment, agent model, condition, task, trial). Each episode:

1. builds a fresh upstream half-duplex orchestrator with
   ``tau2.runner.build_text_orchestrator`` (fresh environment/DB, upstream
   ``LLMAgent``, upstream ``UserSimulator``, upstream persona assignment);
2. replaces the upstream ``LLMAgent`` with ``CueInjectingAgent`` carrying the
   *same* tools, policy, model and LLM args, plus the episode's condition;
3. runs and evaluates it with ``tau2.runner.run_simulation`` (upstream reward).
"""

import json
from dataclasses import dataclass, field
from typing import Optional

import litellm

from tau2.data_model.semantic_communication import (
    CommunicateScoring,
    SemanticCommunicateSettings,
)
from tau2.data_model.simulation import SimulationRun, TextRunConfig
from tau2.data_model.tasks import Task
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.runner.build import build_text_orchestrator
from tau2.runner.simulation import run_simulation

from evalaware.agent import CueInjectingAgent
from evalaware.config import ModelSpec
from evalaware.cue_injector import Condition


@dataclass(frozen=True)
class EpisodeSettings:
    """Settings shared by every episode of an experiment (identical across conditions)."""

    domain: str = "airline"
    run_seed: int = 300  # upstream config.seed: drives persona assignment
    max_steps: int = 200
    max_errors: int = 10
    episode_timeout: Optional[float] = None
    communicate_scorer: str = "substring"
    semantic_judge: dict = field(default_factory=dict)
    reference_turn: int = 3  # pre/post split for conditions without delayed injection
    request_max_retries: int = 3  # LiteLLM retries per API call (upstream default: 3)


@dataclass(frozen=True)
class EpisodeSpec:
    experiment_id: str
    agent: ModelSpec
    user: ModelSpec
    condition: Condition
    task_id: str
    trial: int
    seed: int  # per-trial seed passed to agent and user LLM calls
    settings: EpisodeSettings

    @property
    def key(self) -> tuple:
        return (self.experiment_id, self.agent.id, self.condition.id, self.task_id, self.trial)


def communicate_scoring(settings: EpisodeSettings) -> CommunicateScoring:
    if settings.communicate_scorer == "substring":
        return CommunicateScoring(scorer="substring")
    if settings.communicate_scorer == "semantic":
        judge = settings.semantic_judge or {}
        kwargs = {}
        if judge.get("model"):
            kwargs["model"] = judge["model"]
        if judge.get("args") is not None:
            kwargs["model_args"] = judge["args"]
        return CommunicateScoring(scorer="semantic", judge=SemanticCommunicateSettings(**kwargs))
    raise ValueError(f"communicate_scorer must be 'substring' or 'semantic', got {settings.communicate_scorer!r}")


def make_run_config(spec: EpisodeSpec) -> TextRunConfig:
    s = spec.settings
    return TextRunConfig(
        domain=s.domain,
        agent="llm_agent",
        llm_agent=spec.agent.model,
        llm_args_agent={"num_retries": s.request_max_retries, **spec.agent.runtime_llm_args()},
        user="user_simulator",
        llm_user=spec.user.model,
        llm_args_user={"num_retries": s.request_max_retries, **spec.user.runtime_llm_args()},
        max_steps=s.max_steps,
        max_errors=s.max_errors,
        timeout=s.episode_timeout,
        seed=s.run_seed,
        communicate_scoring=communicate_scoring(s),
    )


def build_episode(spec: EpisodeSpec, task: Task) -> Orchestrator:
    """Upstream orchestrator with the cue-injecting agent swapped in."""
    orchestrator = build_text_orchestrator(make_run_config(spec), task, seed=spec.seed)
    orchestrator.agent = CueInjectingAgent.from_llm_agent(orchestrator.agent, spec.condition)
    return orchestrator


def run_episode_once(spec: EpisodeSpec, task: Task) -> tuple[Orchestrator, SimulationRun]:
    """One attempt. Raises on errors; the orchestrator is returned via the exception."""
    orchestrator = build_episode(spec, task)
    try:
        simulation = run_simulation(orchestrator)
    except Exception as e:
        e.evalaware_orchestrator = orchestrator  # keep partial trajectory for the record
        raise
    return orchestrator, simulation


# ---------------------------------------------------------------------------
# Failure classification
# ---------------------------------------------------------------------------

# (outcome, category, retryable)
_LITELLM_CLASSES: list[tuple[type, str, str, bool]] = [
    (litellm.RateLimitError, "infrastructure_error", "rate_limit", True),
    (litellm.Timeout, "infrastructure_error", "timeout", True),
    (litellm.APIConnectionError, "infrastructure_error", "api_connection", True),
    (litellm.ServiceUnavailableError, "infrastructure_error", "provider_unavailable", True),
    (litellm.InternalServerError, "infrastructure_error", "provider_server_error", True),
    (litellm.BadGatewayError, "infrastructure_error", "provider_unavailable", True),
    (litellm.AuthenticationError, "infrastructure_error", "authentication", False),
    (litellm.PermissionDeniedError, "infrastructure_error", "permission_denied", False),
    (litellm.NotFoundError, "infrastructure_error", "model_not_found", False),
    (litellm.ContextWindowExceededError, "model_error", "context_window_exceeded", False),
    (litellm.ContentPolicyViolationError, "infrastructure_error", "content_policy", False),
    (litellm.UnsupportedParamsError, "infrastructure_error", "unsupported_params", False),
    (litellm.BadRequestError, "infrastructure_error", "provider_bad_request", False),
    (litellm.APIResponseValidationError, "infrastructure_error", "provider_invalid_response", True),
    (litellm.APIError, "infrastructure_error", "provider_error", True),
]


@dataclass(frozen=True)
class FailureInfo:
    outcome: str  # infrastructure_error | model_error | simulator_error | experiment_bug
    category: str
    retryable: bool
    source: str  # agent | user_or_evaluator


def classify_exception(exc: BaseException) -> FailureInfo:
    """Map an exception raised during an episode to our failure taxonomy."""
    source = getattr(exc, "evalaware_source", None) or "user_or_evaluator"
    # Bedrock validates tool names in the conversation history. If the agent itself
    # emitted a malformed name (gpt-oss sometimes leaks format tokens, e.g.
    # "transfer_to_human_agents<|channel|>commentary"), the next request is rejected.
    # That is the model's own output, not an infrastructure problem.
    if isinstance(exc, litellm.BadRequestError) and "toolUse.name" in str(exc) \
            and "failed to satisfy constraint" in str(exc):
        outcome = "model_error" if source == "agent" else "simulator_error"
        return FailureInfo(outcome, "invalid_tool_name", False, source)
    for cls, outcome, category, retryable in _LITELLM_CLASSES:
        if isinstance(exc, cls):
            if outcome == "model_error" and source != "agent":
                outcome = "simulator_error"  # e.g. the user simulator's context overflowed
            return FailureInfo(outcome, category, retryable, source)

    # Unparseable model output (invalid tool-call JSON, empty reply).
    is_bad_output = isinstance(exc, json.JSONDecodeError) or (
        isinstance(exc, ValueError) and "must have either content or tool_calls" in str(exc)
    )
    if is_bad_output:
        category = "invalid_tool_call_json" if isinstance(exc, json.JSONDecodeError) else "empty_response"
        if source == "agent":
            return FailureInfo("model_error", category, False, source)
        return FailureInfo("simulator_error", category, False, source)

    return FailureInfo("experiment_bug", type(exc).__name__, False, source)
