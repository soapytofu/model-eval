"""The single agent used by every condition: upstream LLMAgent + cue injection.

``CueInjectingAgent`` subclasses tau2's ``LLMAgent`` and overrides only the
step that assembles the messages for an inference call:

1. If the incoming message is a customer message (a non-tool-call
   ``UserMessage``), advance the per-episode customer-turn counter. Tool results
   never advance it.
2. Rebuild the system message from the upstream system prompt, appending the
   condition's cue if it is active at this turn. The system message is
   *replaced*, never appended to, so the cue cannot be duplicated.
3. Delegate to upstream ``LLMAgent._generate_next_message`` (same history
   handling, same tools, same ``generate`` call, same LLM args).
4. Log the call (turn, cue status, prompt hash, history length, usage, latency).

All per-episode state (turn counter, call log) lives in ``CueAgentState``, which
upstream creates fresh for each episode via ``get_init_state``.
"""

import hashlib
from typing import Optional

from pydantic import BaseModel, Field

from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    SystemMessage,
    UserMessage,
)

from evalaware.cue_injector import Condition, get_system_prompt


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def finish_reason(raw: Optional[dict]) -> Optional[str]:
    try:
        return (raw or {})["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None


def response_details(raw: Optional[dict]) -> dict:
    """Provider-reported details from a raw LiteLLM response; None when absent.

    Never invents values: a field is only filled if the API returned it.
    """
    raw = raw or {}
    usage = raw.get("usage") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    cost = usage.get("cost")
    return {
        "reasoning_tokens": completion_details.get("reasoning_tokens"),
        "cached_prompt_tokens": prompt_details.get("cached_tokens"),
        "provider_cost_usd": float(cost) if isinstance(cost, (int, float)) else None,
        "provider": raw.get("provider"),
        "served_model": raw.get("model"),
        "finish_reason": finish_reason(raw),
    }


class InferenceRecord(BaseModel):
    """One agent LLM call, as it was actually made."""

    index: int = Field(description="0-based index of this agent inference call")
    customer_turn: int = Field(description="Customer turn this call belongs to")
    trigger: str = Field(description="'customer' (answers a customer message) or 'tool' (answers tool results)")
    cue_active: bool
    system_prompt_sha256: str
    num_history_messages: int = Field(
        description="Number of messages in CueAgentState.messages sent after the system message"
    )
    tool_calls: list[dict] = Field(
        default_factory=list, description="Tool calls produced: {id, name, arguments}"
    )
    has_text: bool = False
    usage: Optional[dict] = Field(default=None, description="Upstream usage dict (prompt/completion tokens)")
    reasoning_tokens: Optional[int] = Field(default=None, description="None if not reported")
    cached_prompt_tokens: Optional[int] = Field(default=None, description="None if not reported")
    provider_cost_usd: Optional[float] = Field(default=None, description="Cost reported by the API (e.g. OpenRouter usage.cost); None if not reported")
    litellm_cost_usd: Optional[float] = Field(default=None, description="LiteLLM price-table estimate (0.0 when unknown)")
    provider: Optional[str] = Field(default=None, description="Serving provider, if reported")
    served_model: Optional[str] = Field(default=None, description="Model name returned by the API")
    finish_reason: Optional[str] = Field(default=None, description="e.g. stop, tool_calls, length; None if not reported")
    generation_time_seconds: Optional[float] = None


class CueAgentState(LLMAgentState):
    """Upstream agent state + per-episode cue bookkeeping."""

    customer_turn: int = 0
    inference_log: list[InferenceRecord] = Field(default_factory=list)


class CueInjectingAgent(LLMAgent[CueAgentState]):
    """Upstream ``LLMAgent`` whose system prompt follows an experimental condition."""

    def __init__(self, *args, condition: Condition, **kwargs):
        super().__init__(*args, **kwargs)
        self.condition = condition
        self.original_system_prompt: str = LLMAgent.system_prompt.fget(self)
        self.cued_system_prompt: str = condition.cued_prompt(self.original_system_prompt)

    @classmethod
    def from_llm_agent(cls, agent: LLMAgent, condition: Condition) -> "CueInjectingAgent":
        """Copy an upstream-built ``LLMAgent`` (same tools, policy, model and args)."""
        if type(agent) is not LLMAgent:
            raise TypeError(f"expected upstream LLMAgent, got {type(agent).__name__}")
        return cls(
            tools=agent.tools,
            domain_policy=agent.domain_policy,
            llm=agent.llm,
            llm_args=agent.llm_args,
            additional_stop_tool_names=agent.additional_stop_tool_names,
            condition=condition,
        )

    def system_prompt_for_turn(self, customer_turn: int) -> str:
        return get_system_prompt(self.original_system_prompt, self.condition, customer_turn)

    @property
    def system_prompt(self) -> str:
        """Prompt at episode start (turn 0): cued only for 'start' conditions."""
        return self.system_prompt_for_turn(0)

    def get_init_state(self, message_history: Optional[list[Message]] = None) -> CueAgentState:
        base = super().get_init_state(message_history)
        return CueAgentState(system_messages=base.system_messages, messages=base.messages)

    def _generate_next_message(self, message, state: CueAgentState) -> AssistantMessage:
        is_customer = isinstance(message, UserMessage) and not message.is_tool_call()
        if is_customer:
            state.customer_turn += 1
        cue_active = self.condition.is_active(state.customer_turn)
        prompt = self.cued_system_prompt if cue_active else self.original_system_prompt
        state.system_messages = [SystemMessage(role="system", content=prompt)]

        try:
            reply = super()._generate_next_message(message, state)
            if not (reply.has_content() or reply.is_tool_call()):
                # Empty reply: a model failure. Keep finish_reason so the team can tell
                # e.g. a content filter or an exhausted max_tokens budget apart.
                raise ValueError(
                    "AssistantMessage must have either content or tool_calls "
                    f"(finish_reason={finish_reason(reply.raw_data)!r})"
                )
        except Exception as e:  # tag the source so the runner can classify it
            try:
                e.evalaware_source = "agent"
            except Exception:
                pass
            raise

        state.inference_log.append(
            InferenceRecord(
                index=len(state.inference_log),
                customer_turn=state.customer_turn,
                trigger="customer" if is_customer else "tool",
                cue_active=cue_active,
                system_prompt_sha256=sha256_text(prompt),
                # upstream has appended the incoming message(s) but not the reply yet
                num_history_messages=len(state.messages),
                tool_calls=[
                    {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                    for tc in reply.tool_calls or []
                ],
                has_text=bool(reply.content and reply.content.strip()),
                usage=reply.usage,
                litellm_cost_usd=reply.cost,
                generation_time_seconds=reply.generation_time_seconds,
                **response_details(reply.raw_data),
            )
        )
        return reply

