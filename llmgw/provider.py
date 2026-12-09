from __future__ import annotations

import asyncio
import random
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from llmgw.clock import Clock


@dataclass(frozen=True)
class ModelSpec:
    name: str
    ttft_base: float
    per_token: float
    capacity: int
    price_per_1k: float


PRICE_PER_1K: dict[str, float] = {
    "large": 0.020,
    "medium": 0.006,
    "small": 0.001,
}

DEFAULT_MODELS: dict[str, ModelSpec] = {
    "large": ModelSpec("large", 0.30, 0.0010, 120_000, PRICE_PER_1K["large"]),
    "medium": ModelSpec("medium", 0.15, 0.0006, 120_000, PRICE_PER_1K["medium"]),
    "small": ModelSpec("small", 0.08, 0.0003, 240_000, PRICE_PER_1K["small"]),
}

JITTER_RANGE = (0.8, 1.2)


def cost(model: str, tokens: int) -> float:
    return tokens / 1000 * PRICE_PER_1K[model]


class CapacityError(Exception):
    status = 429


@dataclass(eq=False)
class _Waiter:
    tokens: int
    admitted: asyncio.Future[None]


class MockProvider:
    """One fake model. Capacity is private; callers only see latency and 429s."""

    def __init__(
        self,
        model: ModelSpec,
        clock: Clock,
        *,
        jitter: Callable[[], float] | None = None,
    ) -> None:
        self._model = model
        self._clock = clock
        self._capacity = model.capacity
        self._in_use = 0
        self._queue: deque[_Waiter] = deque()
        if jitter is None:
            rng = random.Random()
            jitter = lambda: rng.uniform(*JITTER_RANGE)
        self._jitter = jitter

    async def call(
        self, tokens: int, output_tokens: int, on_first_token: Callable[[], None]
    ) -> None:
        await self._acquire(tokens)
        try:
            await self._clock.sleep(self._model.ttft_base * self._jitter())
            on_first_token()
            await self._clock.sleep(output_tokens * self._model.per_token)
        finally:
            self._release(tokens)

    def set_capacity(self, tokens: int) -> None:
        self._capacity = tokens
        self._drain()

    def _fits(self, tokens: int) -> bool:
        # An idle model admits anything, so a call bigger than capacity runs alone.
        return self._in_use == 0 or self._in_use + tokens <= self._capacity

    def _waiting_tokens(self) -> int:
        return sum(w.tokens for w in self._queue if not w.admitted.done())

    def _release(self, tokens: int) -> None:
        self._in_use -= tokens
        self._drain()

    def _drain(self) -> None:
        while self._queue:
            head = self._queue[0]
            if head.admitted.done():
                self._queue.popleft()
                continue
            if not self._fits(head.tokens):
                return
            self._queue.popleft()
            self._in_use += head.tokens
            head.admitted.set_result(None)

    async def _acquire(self, tokens: int) -> None:
        if not self._queue and self._fits(tokens):
            self._in_use += tokens
            return
        if self._waiting_tokens() >= self._capacity:
            raise CapacityError(f"{self._model.name}: wait queue full")
        waiter = _Waiter(tokens, asyncio.get_running_loop().create_future())
        self._queue.append(waiter)
        try:
            await waiter.admitted
        except asyncio.CancelledError:
            if waiter.admitted.done() and not waiter.admitted.cancelled():
                self._release(tokens)
            else:
                if waiter in self._queue:
                    self._queue.remove(waiter)
                self._drain()
            raise
