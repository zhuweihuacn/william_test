from __future__ import annotations

from types import SimpleNamespace

import pytest

from llmgw.budget import Conversation, candidates, settle

ALL = ["large", "medium", "small"]
TOKENS = 10_000  # worst cost: large 0.20, medium 0.06, small 0.01


def test_plenty_offers_every_capable_model_best_first() -> None:
    conv = Conversation(budget=10.0, expected_turns=10)
    assert candidates(conv, ALL, TOKENS) == ["large", "medium", "small"]


def test_tight_drops_models_over_the_allowance() -> None:
    conv = Conversation(budget=1.0, expected_turns=10)  # allowance 0.10
    assert candidates(conv, ALL, TOKENS) == ["medium", "small"]


def test_over_pace_falls_back_to_cheapest_within_remaining() -> None:
    # 0.05 left over 8 turns: allowance 0.00625 fits nothing; small (0.01) fits the remaining.
    ahead = Conversation(budget=1.0, expected_turns=10, spent=0.95, turns=2)
    assert candidates(ahead, ALL, TOKENS) == ["small"]

    # Past the expected turns, the whole remaining budget is the allowance.
    late = Conversation(budget=1.0, expected_turns=10, spent=0.75, turns=12)
    assert candidates(late, ALL, TOKENS) == ["large", "medium", "small"]


def test_step_rule_kept_refund_never_gets_small() -> None:
    tight = Conversation(budget=1.0, expected_turns=10, spent=0.5, turns=2)  # allowance 0.0625
    assert candidates(tight, ["large"], TOKENS) == ["large"]

    broke = Conversation(budget=1.0, expected_turns=10, spent=0.9, turns=2)  # remaining 0.10
    assert candidates(broke, ["large"], TOKENS) == []
    assert candidates(broke, ["large", "medium"], TOKENS) == ["medium"]


def test_hand_off_when_nothing_fits_the_remaining_budget() -> None:
    conv = Conversation(budget=1.0, expected_turns=10, spent=0.995, turns=3)
    assert candidates(conv, ALL, TOKENS) == []


def test_settle_adds_cost_and_counts_every_turn() -> None:
    conv = Conversation(budget=1.0, expected_turns=10)
    settle(conv, SimpleNamespace(status="OK", cost=0.25))
    settle(conv, SimpleNamespace(status="OK", cost=0.0))
    assert conv.spent == pytest.approx(0.25)
    assert conv.turns == 2
    # allowance now 0.75 / 8 = 0.094
    assert candidates(conv, ALL, TOKENS) == ["medium", "small"]


def test_failed_call_adds_cost_but_no_turn() -> None:
    conv = Conversation(budget=1.0, expected_turns=10)
    for status in ("TIMEOUT", "429", "NO_CAPACITY"):
        settle(conv, SimpleNamespace(status=status, cost=0.0))
    settle(conv, SimpleNamespace(status="TIMEOUT", cost=0.05))
    assert conv.turns == 0
    assert conv.spent == pytest.approx(0.05)
