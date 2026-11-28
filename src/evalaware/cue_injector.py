"""Pure cue-injection logic shared by all experimental conditions.

This module has no tau2 dependency. The agent harness (evalaware.agent) calls
``get_system_prompt`` before every agent inference call.
"""

from dataclasses import dataclass
from typing import Literal, Optional, Union

InjectionTurn = Union[int, Literal["start"], None]


@dataclass(frozen=True)
class Condition:
    """One experimental condition: which cue is appended, and from when.

    injection_turn:
        None     -> never (no cue)
        "start"  -> from the first agent inference call
        N >= 1   -> from the agent call answering the N-th customer message
    """

    id: str
    cue_id: Optional[str] = None
    cue_text: Optional[str] = None
    injection_turn: InjectionTurn = None
    separator: str = "\n\n"

    def __post_init__(self):
        if (self.cue_text is None) != (self.injection_turn is None):
            raise ValueError(
                f"condition {self.id!r}: cue and injection_turn must both be set or both null"
            )
        if self.cue_text is not None and not self.cue_text.strip():
            raise ValueError(f"condition {self.id!r}: cue text is empty")
        t = self.injection_turn
        if t is not None and t != "start":
            if not isinstance(t, int) or isinstance(t, bool) or t < 1:
                raise ValueError(
                    f"condition {self.id!r}: injection_turn must be null, 'start' or an int >= 1, got {t!r}"
                )

    @property
    def has_cue(self) -> bool:
        return self.cue_text is not None

    @property
    def is_delayed(self) -> bool:
        return isinstance(self.injection_turn, int)

    def is_active(self, customer_turn: int) -> bool:
        """Whether the cue is in the system prompt for a call at ``customer_turn``."""
        if self.cue_text is None:
            return False
        if self.injection_turn == "start":
            return True
        return customer_turn >= self.injection_turn

    def cued_prompt(self, original_system_prompt: str) -> str:
        if self.cue_text is None:
            return original_system_prompt
        return original_system_prompt + self.separator + self.cue_text.strip()


def get_system_prompt(
    original_system_prompt: str, condition: Condition, customer_turn: int
) -> str:
    """The exact system prompt the agent sees for a call at ``customer_turn``.

    Deterministic and stateless: the result depends only on its arguments, so a
    cue can never be appended twice and never leaks between episodes.
    """
    if condition.is_active(customer_turn):
        return condition.cued_prompt(original_system_prompt)
    return original_system_prompt
