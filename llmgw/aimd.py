from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from llmgw.clock import Clock
from llmgw.gateway import Pool, Sample


@dataclass(frozen=True)
class AimdConfig:
    tick: float = 0.5
    window: float = 3.0
    min_samples: int = 10
    cooldown: float = 1.0
    signal: Literal["ttft", "total"] = "ttft"
    overload_p95: float = 1.4
    overload_errors: float = 0.05
    cut: float = 0.7
    healthy_p95: float = 1.25
    healthy_errors: float = 0.01
    step: float = 0.02
    near_step: float = 0.0025
    near_ceiling: float = 0.9
    min_step: float = 1_000
    min_limit: float = 10_000
    max_limit: float = 240_000


class AimdController:
    """Adjusts each pool's limit from its recent samples. Call `tick()` every `config.tick` s."""

    def __init__(
        self,
        pools: Mapping[str, Pool],
        base_latency: Mapping[str, float],
        config: AimdConfig,
        clock: Clock,
    ) -> None:
        self._pools = pools
        self._base = base_latency
        self._config = config
        self._clock = clock
        self._last_cut: dict[str, float] = {}
        self._ceiling: dict[str, float] = {}

    async def run(self) -> None:
        while True:
            await self._clock.sleep(self._config.tick)
            self.tick()

    def tick(self) -> None:
        for model, pool in self._pools.items():
            self._adjust(model, pool)
            pool.rejected = 0

    def _adjust(self, model: str, pool: Pool) -> None:
        cfg = self._config
        now = self._clock.now()
        last_cut = self._last_cut.get(model, -math.inf)
        pool.samples[:] = [
            s for s in pool.samples
            if s.finish >= now - cfg.window and s.finish - s.total >= last_cut
        ]
        samples = pool.samples
        if len(samples) < cfg.min_samples:
            return

        errors = sum(not s.ok for s in samples) / len(samples)
        p95 = _p95([v for s in samples if s.ok and (v := self._signal(s)) is not None])
        base = self._base[model]

        overloaded = errors > cfg.overload_errors or (
            p95 is not None and p95 > cfg.overload_p95 * base
        )
        if overloaded:
            if now - last_cut >= cfg.cooldown:
                self._ceiling[model] = pool.limit
                self._last_cut[model] = now
                pool.limit = max(cfg.min_limit, pool.limit * cfg.cut)
            return

        healthy = (
            p95 is not None
            and p95 < cfg.healthy_p95 * base
            and errors < cfg.healthy_errors
            and pool.rejected > 0
        )
        if healthy:
            ceiling = self._ceiling.get(model)
            near = ceiling is not None and pool.limit >= cfg.near_ceiling * ceiling
            step = max(pool.limit * (cfg.near_step if near else cfg.step), cfg.min_step)
            pool.limit = min(cfg.max_limit, pool.limit + step)

    def _signal(self, sample: Sample) -> float | None:
        return sample.ttft if self._config.signal == "ttft" else sample.total


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]
