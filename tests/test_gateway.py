from __future__ import annotations

import asyncio

import pytest

from llmgw.clock import FakeClock
from llmgw.gateway import Gateway
from llmgw.provider import CapacityError, cost

LIMITS = {"large": 1_000, "medium": 1_000, "small": 1_000}


class FakeProvider:
    def __init__(self, clock: FakeClock, *, ttft: float = 0.01, per_token: float = 0.001,
                 fail: bool = False) -> None:
        self.clock = clock
        self.ttft = ttft
        self.per_token = per_token
        self.fail = fail
        self.calls = 0
        self.cancelled = 0

    async def call(self, tokens, output_tokens, on_first_token) -> None:
        self.calls += 1
        if self.fail:
            raise CapacityError("busy")
        try:
            await self.clock.sleep(self.ttft)
            on_first_token()
            await self.clock.sleep(output_tokens * self.per_token)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


def make(**overrides):
    clock = FakeClock()
    providers = {name: FakeProvider(clock, **overrides.get(name, {})) for name in LIMITS}
    return Gateway(providers, clock, dict(LIMITS)), providers, clock


def chat(gw, candidates, *, priority="normal", brand="a", tokens=100, output_tokens=10,
         max_tokens=50) -> asyncio.Task:
    return asyncio.create_task(
        gw.chat(candidates, priority, brand, tokens, output_tokens, max_tokens)
    )


async def test_first_candidate_with_room_normal_80_vip_100() -> None:
    gw, _, clock = make()
    holds = [chat(gw, ["large", "small"], brand=b, tokens=400) for b in ("a", "b")]
    await clock.advance(0)

    normal = chat(gw, ["large", "small"], brand="c", tokens=100)
    vip = chat(gw, ["large", "small"], priority="vip", brand="d", tokens=100)
    await clock.advance(5.0)

    assert [h.result().model for h in holds] == ["large", "large"]
    assert normal.result().model == "small"
    assert normal.result().skipped == [("large", "full")]
    assert vip.result().model == "large"
    assert vip.result().skipped == []
    assert gw.pools["large"].rejected == 1


async def test_brand_share_capped_at_40_percent() -> None:
    gw, _, clock = make()
    hold = chat(gw, ["large", "small"], brand="x", tokens=400)
    await clock.advance(0)

    same_brand = chat(gw, ["large", "small"], brand="x", tokens=100)
    other_brand = chat(gw, ["large", "small"], brand="y", tokens=100)
    await clock.advance(5.0)

    assert hold.result().model == "large"
    assert same_brand.result().model == "small"
    assert same_brand.result().skipped == [("large", "brand_share")]
    assert other_brand.result().model == "large"
    assert gw.pools["large"].rejected == 1


async def test_no_room_returns_no_capacity_without_calling_or_queueing() -> None:
    gw, providers, clock = make()
    for brand in ("a", "b"):
        chat(gw, ["large"], brand=brand, tokens=400)
    await clock.advance(0)

    probe = chat(gw, ["large"], brand="c", tokens=100)
    await clock.advance(0)

    assert probe.done()
    decision = probe.result()
    assert decision.status == "NO_CAPACITY"
    assert decision.model is None
    assert decision.latency == 0.0
    assert decision.cost == 0.0
    assert providers["large"].calls == 2
    assert providers["medium"].calls == providers["small"].calls == 0


async def test_deadline_covers_first_token_only() -> None:
    gw, providers, clock = make(large={"ttft": 3.0})
    slow = chat(gw, ["large", "small"])

    await clock.advance(1.9)
    assert not slow.done()
    await clock.advance(0.2)
    assert slow.done()
    decision = slow.result()
    assert decision.status == "TIMEOUT"
    assert decision.model == "large"
    assert decision.latency == pytest.approx(2.0)
    assert decision.ttft is None
    assert providers["large"].cancelled == 1
    assert providers["small"].calls == 0

    gw, _, clock = make(large={"ttft": 0.5, "per_token": 0.01})
    long_answer = chat(gw, ["large"], output_tokens=250, max_tokens=250, tokens=300)
    await clock.advance(10.0)
    decision = long_answer.result()
    assert decision.status == "OK"
    assert decision.latency == pytest.approx(0.5 + 2.5)


async def test_429_before_output_retries_next_candidate_once() -> None:
    gw, providers, clock = make(large={"fail": True}, medium={"fail": True})

    recovered = chat(gw, ["large", "small"])
    await clock.advance(5.0)
    assert recovered.result().status == "OK"
    assert recovered.result().model == "small"
    assert (providers["large"].calls, providers["small"].calls) == (1, 1)

    exhausted = chat(gw, ["large", "medium", "small"])
    await clock.advance(5.0)
    assert exhausted.result().status == "429"
    assert providers["medium"].calls == 1
    assert providers["small"].calls == 1


async def test_second_429_returns_429() -> None:
    gw, providers, clock = make(large={"fail": True}, medium={"fail": True})
    task = chat(gw, ["large", "medium", "small"])
    await clock.advance(5.0)

    decision = task.result()
    assert decision.status == "429"
    assert decision.model == "medium"
    assert decision.cost == 0.0
    assert providers["small"].calls == 0


async def test_429_with_no_next_candidate_returns_429() -> None:
    gw, providers, clock = make(large={"fail": True})
    task = chat(gw, ["large"])
    await clock.advance(5.0)

    decision = task.result()
    assert decision.status == "429"
    assert decision.model == "large"
    assert decision.cost == 0.0
    assert providers["large"].calls == 1


async def test_tokens_released_and_samples_recorded_on_every_path() -> None:
    gw, providers, clock = make(medium={"fail": True}, small={"ttft": 3.0})
    retried = chat(gw, ["medium", "large"])
    timed_out = chat(gw, ["small"])
    cancelled = chat(gw, ["large"], output_tokens=1_000, max_tokens=1_000, tokens=300)

    await clock.advance(0.05)
    cancelled.cancel()
    await clock.advance(5.0)

    assert retried.result().status == "OK"
    assert timed_out.result().status == "TIMEOUT"
    assert cancelled.cancelled()
    assert providers["large"].cancelled == 1

    for pool in gw.pools.values():
        assert pool.in_flight == 0
        assert sum(pool.brand_in_flight.values()) == 0

    [ok] = gw.pools["large"].samples
    assert ok.ok is True
    assert ok.ttft == pytest.approx(0.01)
    assert ok.total == pytest.approx(0.01 + 10 * 0.001)
    assert ok.finish == pytest.approx(0.02)
    [rejected] = gw.pools["medium"].samples
    assert rejected.ok is False
    [late] = gw.pools["small"].samples
    assert late.ok is False
    assert late.ttft is None


async def test_decision_reports_usage_and_cost() -> None:
    gw, _, clock = make(small={"ttft": 3.0})
    ok = chat(gw, ["large"], tokens=300, max_tokens=250, output_tokens=100)
    timed_out = chat(gw, ["small"])
    await clock.advance(5.0)

    decision = ok.result()
    assert decision.status == "OK"
    assert decision.model == "large"
    assert decision.ttft == pytest.approx(0.01)
    assert decision.latency == pytest.approx(0.01 + 100 * 0.001)
    assert decision.tokens_used == 300 - 250 + 100
    assert decision.cost == pytest.approx(cost("large", 150))
    assert timed_out.result().cost == 0.0
