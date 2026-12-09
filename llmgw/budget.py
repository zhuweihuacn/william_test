from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from llmgw.provider import cost


class Settled(Protocol):
    status: str
    cost: float


@dataclass
class Conversation:
    budget: float
    expected_turns: int
    spent: float = 0.0
    turns: int = 0

    @property
    def remaining(self) -> float:
        return self.budget - self.spent

    @property
    def allowance(self) -> float:
        return self.remaining / max(1, self.expected_turns - self.turns)


def candidates(conv: Conversation, capable: Sequence[str], tokens: int) -> list[str]:
    """Capable models (best first) affordable this turn; [] means hand off."""
    allowance = conv.allowance
    affordable = [m for m in capable if cost(m, tokens) <= allowance]
    if affordable:
        return affordable
    within_remaining = [m for m in capable if cost(m, tokens) <= conv.remaining]
    if not within_remaining:
        return []
    return [min(within_remaining, key=lambda m: cost(m, tokens))]


def settle(conv: Conversation, decision: Settled) -> None:
    conv.spent += decision.cost
    if decision.status == "OK":
        conv.turns += 1
