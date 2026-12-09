from __future__ import annotations

import pytest

from llmgw.aimd import AimdConfig, AimdController
from llmgw.clock import FakeClock
from llmgw.gateway import Pool, Sample

BASE = 0.1
FAST = 0.1  # < 1.25 x base
MID = 0.13  # between 1.25 x and 1.4 x base
SLOW = 0.2  # > 1.4 x base


def add(pool: Pool, clock: FakeClock, n: int, ttft: float, total: float | None = None,
        ok: bool = True) -> None:
    total = ttft if total is None else total
    for _ in range(n):
        pool.samples.append(Sample(clock.now(), total, ttft if ok else None, ok))


def make(limit: float = 1_000, **config) -> tuple[AimdController, Pool, FakeClock]:
    clock = FakeClock()
    pool = Pool(limit)
    config.setdefault("min_limit", 10)
    config.setdefault("max_limit", 100_000)
    config.setdefault("min_step", 1)
    ctl = AimdController({"m": pool}, {"m": BASE}, AimdConfig(**config), clock)
    return ctl, pool, clock


def test_too_few_samples_no_change() -> None:
    ctl, pool, clock = make()
    add(pool, clock, 9, SLOW)
    pool.rejected = 1
    ctl.tick()
    assert pool.limit == 1_000


def test_overload_cuts_by_30_percent() -> None:
    ctl, slow, clock = make()
    add(slow, clock, 10, SLOW)
    ctl.tick()
    assert slow.limit == pytest.approx(700)

    ctl, errors, clock = make()
    add(errors, clock, 18, FAST)
    add(errors, clock, 2, FAST, ok=False)
    ctl.tick()
    assert errors.limit == pytest.approx(700)


def test_no_ok_samples_judged_on_errors_only() -> None:
    ctl, pool, clock = make()
    add(pool, clock, 10, FAST, ok=False)
    ctl.tick()
    assert pool.limit == pytest.approx(700)


async def test_cut_at_most_once_per_cooldown() -> None:
    ctl, pool, clock = make()
    add(pool, clock, 10, SLOW)
    ctl.tick()
    assert pool.limit == pytest.approx(700)

    await clock.advance(0.5)
    add(pool, clock, 10, SLOW)
    ctl.tick()
    assert pool.limit == pytest.approx(700)

    await clock.advance(0.5)
    ctl.tick()
    assert pool.limit == pytest.approx(490)


def test_between_thresholds_holds() -> None:
    ctl, pool, clock = make()
    add(pool, clock, 10, MID)
    pool.rejected = 1
    ctl.tick()
    assert pool.limit == 1_000


def test_healthy_without_demand_holds() -> None:
    ctl, pool, clock = make()
    add(pool, clock, 10, FAST)
    pool.rejected = 0
    ctl.tick()
    assert pool.limit == 1_000


def test_healthy_with_demand_and_no_ceiling_grows_quarter_percent_and_resets_rejected() -> None:
    ctl, pool, clock = make()
    add(pool, clock, 10, FAST)
    pool.rejected = 3
    ctl.tick()
    assert pool.limit == pytest.approx(1_002.5)
    assert pool.rejected == 0


async def test_growth_slows_to_quarter_percent_near_ceiling() -> None:
    ctl, pool, clock = make()
    add(pool, clock, 10, SLOW)
    ctl.tick()
    assert pool.limit == pytest.approx(700)

    prev = pool.limit
    for _ in range(20):
        await clock.advance(0.5)
        add(pool, clock, 10, FAST)
        pool.rejected = 1
        ctl.tick()
        expected = 1.02 if prev < 0.9 * 1_000 else 1.0025
        assert pool.limit / prev == pytest.approx(expected)
        prev = pool.limit
    assert pool.limit > 900


def test_limit_kept_within_bounds_and_min_step() -> None:
    clock = FakeClock()
    pools = {"top": Pool(995), "bottom": Pool(12), "tiny": Pool(20)}
    config = AimdConfig(min_limit=10, max_limit=1_000, min_step=5)
    ctl = AimdController(pools, {m: BASE for m in pools}, config, clock)
    add(pools["top"], clock, 10, FAST)
    add(pools["bottom"], clock, 10, SLOW)
    add(pools["tiny"], clock, 10, FAST)
    pools["top"].rejected = pools["tiny"].rejected = 1

    ctl.tick()
    assert pools["top"].limit == pytest.approx(1_000)
    assert pools["bottom"].limit == pytest.approx(10)
    assert pools["tiny"].limit == pytest.approx(25)


async def test_old_samples_ignored_and_dropped() -> None:
    ctl, pool, clock = make()
    add(pool, clock, 10, SLOW)
    await clock.advance(3.5)
    add(pool, clock, 10, FAST)
    pool.rejected = 1
    ctl.tick()
    assert pool.limit == pytest.approx(1_002.5)
    assert len(pool.samples) == 10

    ctl, pool, clock = make()
    add(pool, clock, 10, SLOW)
    ctl.tick()
    await clock.advance(1.0)
    # Finished after the cut but started 0.5 s before it.
    add(pool, clock, 10, SLOW, total=1.5)
    ctl.tick()
    assert pool.limit == pytest.approx(700)
    assert pool.samples == []


def test_quarter_percent_errors_still_grows() -> None:
    ctl, pool, clock = make()
    add(pool, clock, 399, FAST)
    add(pool, clock, 1, FAST, ok=False)
    pool.rejected = 1
    ctl.tick()
    assert pool.limit == pytest.approx(1_002.5)


async def test_many_cuts_never_drop_below_default_min_limit() -> None:
    clock = FakeClock()
    pool = Pool(120_000)
    ctl = AimdController({"m": pool}, {"m": BASE}, AimdConfig(), clock)
    for _ in range(20):
        add(pool, clock, 10, SLOW)
        ctl.tick()
        assert pool.limit >= 10_000
        await clock.advance(1.0)
    assert pool.limit == 10_000


def test_long_answers_cut_only_with_total_signal() -> None:
    ctl, pool, clock = make(signal="ttft")
    add(pool, clock, 10, FAST, total=2.0)
    pool.rejected = 1
    ctl.tick()
    assert pool.limit == pytest.approx(1_002.5)

    ctl, pool, clock = make(signal="total")
    add(pool, clock, 10, FAST, total=2.0)
    pool.rejected = 1
    ctl.tick()
    assert pool.limit == pytest.approx(700)
