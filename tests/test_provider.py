from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass

import pytest

from llmgw.clock import FakeClock
from llmgw.models import DEFAULT_MODELS
from llmgw.provider import CapacityError, MockProvider, ProviderRequest

LARGE = DEFAULT_MODELS["large"]


def req(est: int, out: int) -> ProviderRequest:
    return ProviderRequest(input_tokens=est - out, max_tokens=out)


def make(clock: FakeClock, *, capacity: int | None = None, **kwargs) -> MockProvider:
    provider = MockProvider(LARGE, clock, output_tokens=lambda r: r.max_tokens, **kwargs)
    if capacity is not None:
        provider.set_capacity(capacity)
    return provider


def hold_time(out: int) -> float:
    return LARGE.ttft_base + (out - 1) * LARGE.per_token


@dataclass
class Trace:
    start: float = 0.0
    first: float | None = None
    end: float | None = None
    tokens: int = 0
    error: CapacityError | None = None

    @property
    def ttft(self) -> float:
        assert self.first is not None
        return self.first - self.start

    @property
    def total(self) -> float:
        assert self.end is not None
        return self.end - self.start


async def consume(
    provider: MockProvider,
    clock: FakeClock,
    request: ProviderRequest,
    trace: Trace,
    stop_after: int | None = None,
) -> None:
    trace.start = clock.now()
    try:
        async with contextlib.aclosing(provider.stream(request)) as stream:
            async for _ in stream:
                if trace.first is None:
                    trace.first = clock.now()
                trace.tokens += 1
                if stop_after is not None and trace.tokens >= stop_after:
                    break
    except CapacityError as err:
        trace.error = err
    trace.end = clock.now()


def start(provider, clock, request, stop_after=None) -> tuple[Trace, asyncio.Task]:
    trace = Trace()
    task = asyncio.create_task(consume(provider, clock, request, trace, stop_after))
    return trace, task


def assert_idle(provider: MockProvider) -> None:
    stats = provider.stats()
    assert (stats.in_use, stats.running, stats.waiting) == (0, 0, 0)


async def test_under_capacity_runs_concurrently() -> None:
    clock = FakeClock()
    provider = make(clock)
    calls = [start(provider, clock, req(5_000, 100)) for _ in range(3)]

    await clock.advance(0)
    stats = provider.stats()
    assert (stats.running, stats.waiting, stats.in_use) == (3, 0, 15_000)

    await clock.advance(1.0)
    for trace, _ in calls:
        assert trace.ttft == pytest.approx(LARGE.ttft_base)
        assert trace.tokens == 100
    assert_idle(provider)


async def test_over_capacity_waits_for_first_release() -> None:
    clock = FakeClock()
    provider = make(clock)
    calls = [start(provider, clock, req(5_000, 100)) for _ in range(7)]

    await clock.advance(0)
    stats = provider.stats()
    assert (stats.running, stats.waiting, stats.in_use) == (6, 1, 30_000)

    await clock.advance(2.0)
    for trace, _ in calls[:6]:
        assert trace.ttft == pytest.approx(LARGE.ttft_base)
    waiter = calls[6][0]
    assert waiter.ttft == pytest.approx(hold_time(100) + LARGE.ttft_base)
    assert waiter.tokens == 100
    assert_idle(provider)


async def test_way_over_capacity_rejects_immediately_when_queue_full() -> None:
    clock = FakeClock()
    provider = make(clock, capacity=10_000, max_queue=2)
    calls = [start(provider, clock, req(10_000, 100)) for _ in range(5)]

    await clock.advance(0)
    stats = provider.stats()
    assert (stats.running, stats.waiting) == (1, 2)
    for trace, task in calls[3:]:
        assert task.done()
        assert isinstance(trace.error, CapacityError)
        assert trace.error.status == 429
        assert trace.end == 0.0
        assert trace.tokens == 0

    await clock.advance(5.0)
    for trace, _ in calls[:3]:
        assert trace.error is None
        assert trace.tokens == 100
    assert_idle(provider)


async def test_call_bigger_than_capacity_runs_alone() -> None:
    clock = FakeClock()
    provider = make(clock)
    small_first, _ = start(provider, clock, req(5_000, 100))
    big, _ = start(provider, clock, req(40_000, 100))
    small_after, _ = start(provider, clock, req(1_000, 100))

    await clock.advance(0)
    stats = provider.stats()
    # The small call behind the big one would fit, but strict FIFO holds it.
    assert (stats.running, stats.waiting, stats.in_use) == (1, 2, 5_000)

    await clock.advance(0.5)
    stats = provider.stats()
    assert (stats.running, stats.waiting, stats.in_use) == (1, 1, 40_000)

    await clock.advance(2.0)
    assert big.ttft == pytest.approx(hold_time(100) + LARGE.ttft_base)
    assert big.tokens == 100
    assert small_after.first is not None and big.end is not None
    assert small_after.first > big.end
    assert small_after.ttft == pytest.approx(2 * hold_time(100) + LARGE.ttft_base)
    assert_idle(provider)


async def test_capacity_change_at_runtime() -> None:
    clock = FakeClock()
    provider = make(clock, capacity=10_000)
    first, _ = start(provider, clock, req(10_000, 100))
    waiter, _ = start(provider, clock, req(10_000, 100))

    await clock.advance(0.1)
    assert provider.stats().waiting == 1

    provider.set_capacity(20_000)
    await clock.advance(0)
    stats = provider.stats()
    assert (stats.running, stats.waiting, stats.in_use) == (2, 0, 20_000)

    await clock.advance(0.1)
    provider.set_capacity(10_000)
    late, _ = start(provider, clock, req(5_000, 100))
    await clock.advance(0)
    stats = provider.stats()
    assert (stats.running, stats.waiting, stats.capacity) == (2, 1, 10_000)

    await clock.advance(3.0)
    assert waiter.ttft == pytest.approx(0.1 + LARGE.ttft_base)
    assert first.tokens == waiter.tokens == 100
    # Admitted only once both 10,000-token calls released (the waiter at 0.1 + hold).
    assert late.ttft == pytest.approx(0.1 + hold_time(100) - 0.2 + LARGE.ttft_base)
    assert_idle(provider)


async def test_long_answer_does_not_slow_ttft() -> None:
    clock = FakeClock()
    provider = make(clock)
    short, _ = start(provider, clock, req(1_050, 50))
    long, _ = start(provider, clock, req(2_500, 1_500))

    await clock.advance(5.0)
    assert short.ttft == pytest.approx(LARGE.ttft_base)
    assert long.ttft == pytest.approx(LARGE.ttft_base)
    assert (short.tokens, long.tokens) == (50, 1_500)
    assert long.total - short.total == pytest.approx(1_450 * LARGE.per_token)
    assert_idle(provider)


async def test_default_output_length_is_bounded() -> None:
    clock = FakeClock()
    provider = MockProvider(LARGE, clock)
    capped, _ = start(provider, clock, ProviderRequest(input_tokens=100, max_tokens=10))
    free, _ = start(provider, clock, ProviderRequest(input_tokens=100, max_tokens=2_000))

    await clock.advance(10.0)
    assert 1 <= capped.tokens <= 10
    assert 50 <= free.tokens <= 1_500
    assert_idle(provider)


async def test_no_leaks_on_cancel() -> None:
    clock = FakeClock()
    provider = make(clock, capacity=10_000)
    streaming, streaming_task = start(provider, clock, req(10_000, 1_000))
    _, waiter_task = start(provider, clock, req(10_000, 100))
    breaker, _ = start(provider, clock, req(10_000, 100), stop_after=5)
    last, _ = start(provider, clock, req(10_000, 100))

    await clock.advance(0)
    stats = provider.stats()
    assert (stats.running, stats.waiting, stats.in_use) == (1, 3, 10_000)

    waiter_task.cancel()
    await clock.advance(0)
    stats = provider.stats()
    assert (stats.running, stats.waiting, stats.in_use) == (1, 2, 10_000)

    await clock.advance(0.5)
    assert streaming.tokens > 0
    streaming_task.cancel()
    await clock.advance(0)
    stats = provider.stats()
    assert (stats.running, stats.waiting, stats.in_use) == (1, 1, 10_000)

    await clock.advance(0.31)
    assert breaker.tokens == 5
    assert breaker.end is not None
    stats = provider.stats()
    assert (stats.running, stats.waiting, stats.in_use) == (1, 0, 10_000)

    await clock.advance(5.0)
    assert last.tokens == 100
    assert_idle(provider)
