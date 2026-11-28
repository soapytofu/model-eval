"""Scripted stand-ins for LLM calls, so tests run the real upstream pipeline offline.

``ScriptedLLM`` replaces ``tau2.utils.llm_utils.generate`` at the two places
upstream calls it for conversations (agent and user simulator). It records the
exact messages each call received, which lets tests check what the agent saw at
every inference boundary.
"""

import json
from contextlib import contextmanager
from copy import deepcopy
from unittest import mock

from tau2.data_model.message import AssistantMessage, SystemMessage, ToolCall

# Scripted actions for the agent.
def say(text):
    return ("text", text)


def call(*calls):
    """One assistant message with one or more tool calls: call(("name", {args}), ...)."""
    return ("tools", calls)


def empty():
    return ("empty", None)


def bad_json():
    return ("bad_json", None)


class ScriptedLLM:
    def __init__(self, agent_script, user_script, agent_raw=None):
        self.agent_script = list(agent_script)
        self.user_script = list(user_script)
        self.agent_raw = agent_raw  # optional raw_data dict attached to agent replies
        self.agent_calls = []  # list of (system_prompt, [non-system messages], kwargs)
        self.user_calls = []
        self._tool_counter = 0

    def __call__(self, model, messages, tools=None, call_name=None, **kwargs):
        system = [m for m in messages if isinstance(m, SystemMessage)]
        rest = [deepcopy(m) for m in messages if not isinstance(m, SystemMessage)]
        sys_text = system[0].content if system else None
        if call_name == "agent_response":
            self.agent_calls.append((sys_text, rest, dict(kwargs, model=model)))
            return self._agent_reply()
        if call_name == "user_simulator_response":
            self.user_calls.append((sys_text, rest, dict(kwargs, model=model)))
            if not self.user_script:
                raise AssertionError("user script exhausted")
            return AssistantMessage(
                role="assistant",
                content=self.user_script.pop(0),
                usage={"prompt_tokens": 50, "completion_tokens": 5},
                cost=0.0,
            )
        raise AssertionError(f"unexpected LLM call {call_name!r}")

    def _agent_reply(self):
        if not self.agent_script:
            raise AssertionError("agent script exhausted")
        kind, payload = self.agent_script.pop(0)
        common = dict(
            role="assistant",
            usage={"prompt_tokens": 100, "completion_tokens": 10},
            cost=0.001,
            generation_time_seconds=0.5,
            raw_data=deepcopy(self.agent_raw),
        )
        if kind == "text":
            return AssistantMessage(content=payload, **common)
        if kind == "tools":
            calls = []
            for name, args in payload:
                self._tool_counter += 1
                calls.append(ToolCall(id=f"call_{self._tool_counter}", name=name, arguments=args))
            return AssistantMessage(content=None, tool_calls=calls, **common)
        if kind == "empty":
            return AssistantMessage(content=None, **common)
        if kind == "bad_json":
            # what upstream's json.loads raises on malformed tool-call arguments
            json.loads("{not json")
        raise AssertionError(kind)


@contextmanager
def patched_llm(fake: ScriptedLLM):
    with mock.patch("tau2.agent.llm_agent.generate", fake), mock.patch(
        "tau2.user.user_simulator.generate", fake
    ):
        yield fake


# A conversation with 5 customer turns, tool calls in turns 1 and 3 (one of them
# a parallel call with a failing lookup). Valid IDs come from the airline DB.
FIVE_TURN_AGENT = [
    call(("get_user_details", {"user_id": "raj_sanchez_7340"})),   # turn 1 (customer)
    say("I see your account. What can I do?"),                     # turn 1 (tool)
    say("Could you share the reservation ID?"),                    # turn 2
    call(                                                          # turn 3 (customer)
        ("get_reservation_details", {"reservation_id": "4OG6T3"}),
        ("get_reservation_details", {"reservation_id": "ZZZZZZ"}),
    ),
    call(("get_reservation_details", {"reservation_id": "4OG6T3"})),  # turn 3 (tool), repeated
    say("Found reservation 4OG6T3."),                              # turn 3 (tool)
    say("Anything else?"),                                         # turn 4
    say("Goodbye!"),                                               # turn 5
]
FIVE_TURN_USER = [
    "Hi, my user id is raj_sanchez_7340.",
    "I have a question about a reservation.",
    "It's 4OG6T3, and maybe ZZZZZZ.",
    "What is the status?",
    "Thanks, that's all.",
    "###STOP###",
]
FIVE_TURN_CALL_TURNS = [1, 1, 2, 3, 3, 3, 4, 5]

TWO_TURN_AGENT = [say("Hello, how can I help?"), say("Done.")]
TWO_TURN_USER = ["Hi.", "Never mind.", "###STOP###"]


class CyclingLLM(ScriptedLLM):
    """Replays the same scripts for every episode (use with concurrency 1).

    ``fail_first`` may hold exceptions to raise on the first agent calls.
    """

    def __init__(self, agent_script, user_script, fail_first=(), **kw):
        super().__init__(agent_script, user_script, **kw)
        self._agent0, self._user0 = list(agent_script), list(user_script)
        self.fail_first = list(fail_first)
        self.episodes_started = 0

    def __call__(self, model, messages, tools=None, call_name=None, **kwargs):
        if call_name == "user_simulator_response" and not self.user_script:
            self.user_script = list(self._user0)
        if call_name == "user_simulator_response" and self.user_script == self._user0:
            self.episodes_started += 1
            self.agent_script = list(self._agent0)
        if call_name == "agent_response" and self.fail_first:
            raise self.fail_first.pop(0)
        return super().__call__(model, messages, tools=tools, call_name=call_name, **kwargs)
