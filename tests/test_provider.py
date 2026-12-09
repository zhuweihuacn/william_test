from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest

from llmgw.clock import FakeClock
from llmgw.provider import CapacityError, MockProvider, ModelSpec, cost

TINY = ModelSpec(name="tiny", ttft_base=0.01, per_token=0.001, capacity=100, price_per_1k=0.0)
BASE = TINY.ttft_base
PER = TINY.per_token


@dataclass
class Rec:
    start: float = 0.0
    first: float | None = None
    end: float | None = None
    error: CapacityError | None = None

    @property
    def ttft(self) -> float:
        assert self.first is not None
        return self.first - self.start


async def _run(provider: MockProvider, clock: FakeClock, tokens: int, out: int, rec: Rec) -> None:
    rec.start = clock.now()

    def on_first_token() -> None:
        rec.first = clock.now()

    try:
        await provider.call(tokens, out, on_first_token)
    except CapacityError as err:
        rec.error = err
    rec.end = clock.now()


def start(provider: MockProvider, clock: FakeClock, tokens: int, out: int) -> tuple[Rec, asyncio.Task]:
    rec = Rec()
    return rec, asyncio.create_task(_run(provider, clock, tokens, out, rec))


def make() -> tuple[MockProvider, FakeClock]:
    clock = FakeClock()
    return MockProvider(TINY, clock, jitter=lambda: 1.0), clock


async def test_under_capacity_all_run_at_once() -> None:
    provider, clock = make()
    calls = [start(provider, clock, 30, 10) for _ in range(3)]

    await clock.advance(1.0)
    for rec, _ in calls:
        assert rec.error is None
        assert rec.ttft == pytest.approx(BASE)
        assert rec.end == pytest.approx(BASE + 10 * PER)


async def test_over_capacity_waits_instead_of_failing() -> None:
    provider, clock = make()
    a, _ = start(provider, clock, 50, 10)
    b, _ = start(provider, clock, 50, 10)
    c, _ = start(provider, clock, 50, 10)

    await clock.advance(1.0)
    assert c.error is None
    assert c.first is not None and a.end is not None and b.end is not None
    assert c.first > max(a.end, b.end)


async def test_way_over_capacity_rejects_at_once() -> None:
    provider, clock = make()
    calls = [start(provider, clock, 50, 10) for _ in range(6)]

    await clock.advance(0)
    for rec, task in calls[4:]:
        assert task.done()
        assert isinstance(rec.error, CapacityError)
        assert rec.error.status == 429
        assert rec.end == 0.0
        assert rec.first is None

    await clock.advance(1.0)
    for rec, _ in calls[:4]:
        assert rec.error is None
        assert rec.first is not None


async def test_call_bigger_than_capacity_runs_alone() -> None:
    provider, clock = make()
    small, _ = start(provider, clock, 50, 10)
    big, _ = start(provider, clock, 150, 10)

    await clock.advance(0.025)
    late, _ = start(provider, clock, 10, 10)

    await clock.advance(1.0)
    assert big.error is None and late.error is None
    assert big.first is not None and small.end is not None
    assert big.first > small.end
    assert big.ttft == pytest.approx(BASE + 10 * PER + BASE)
    assert late.first is not None and big.end is not None
    assert late.first > big.end


async def test_capacity_change_at_runtime() -> None:
    provider, clock = make()
    holder, _ = start(provider, clock, 100, 100)
    waiter, _ = start(provider, clock, 50, 100)

    await clock.advance(0.02)
    assert waiter.first is None
    provider.set_capacity(150)
    await clock.advance(0.03)
    assert waiter.ttft == pytest.approx(0.02 + BASE)

    provider.set_capacity(50)
    late, _ = start(provider, clock, 50, 10)
    await clock.advance(1.0)
    assert holder.end == pytest.approx(BASE + 100 * PER)
    assert waiter.end == pytest.approx(0.02 + BASE + 100 * PER)
    assert late.first == pytest.approx(waiter.end + BASE)


async def test_long_answer_has_normal_ttft() -> None:
    provider, clock = make()
    short, _ = start(provider, clock, 10, 10)
    long, _ = start(provider, clock, 10, 1_000)

    await clock.advance(5.0)
    assert short.ttft == pytest.approx(BASE)
    assert long.ttft == pytest.approx(BASE)
    assert long.end is not None and long.first is not None
    assert long.end - long.first == pytest.approx(1_000 * PER)


async def test_waiting_shows_up_in_ttft() -> None:
    provider, clock = make()
    holder, _ = start(provider, clock, 100, 100)

    await clock.advance(0.05)
    waiter, _ = start(provider, clock, 50, 10)

    await clock.advance(1.0)
    assert holder.end == pytest.approx(BASE + 100 * PER)
    assert waiter.ttft == pytest.approx(holder.end - 0.05 + BASE)


async def test_no_leaks_on_cancel() -> None:
    provider, clock = make()
    running, running_task = start(provider, clock, 100, 1_000)
    _, waiting_task = start(provider, clock, 60, 10)
    other, _ = start(provider, clock, 40, 10)

    await clock.advance(0.05)
    waiting_task.cancel()
    await clock.advance(0)
    # Fails with 429 if the cancelled waiter's 60 tokens still count as waiting.
    late, _ = start(provider, clock, 50, 10)

    await clock.advance(0.05)
    assert running.first is not None
    running_task.cancel()

    await clock.advance(1.0)
    assert waiting_task.cancelled() and running_task.cancelled()
    assert late.error is None
    assert other.first == pytest.approx(0.1 + BASE)
    assert late.first == pytest.approx(0.1 + BASE)

    # Fails to start at once if any cancelled call still holds tokens.
    fresh, _ = start(provider, clock, 100, 10)
    await clock.advance(1.0)
    assert fresh.ttft == pytest.approx(BASE)


def test_cost_uses_price_per_1k() -> None:
    assert cost("large", 1_500) == pytest.approx(0.030)
    assert cost("medium", 1_000) == pytest.approx(0.006)
    assert cost("small", 0) == 0.0
