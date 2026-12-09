from __future__ import annotations

import asyncio
import random
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from llmgw.clock import Clock
from llmgw.models import DEFAULT_MAX_QUEUE, ModelSpec

MIN_OUTPUT_TOKENS = 50
MAX_OUTPUT_TOKENS = 1_500


@dataclass(frozen=True)
class ProviderRequest:
    input_tokens: int
    max_tokens: int

    @property
    def est_tokens(self) -> int:
        return self.input_tokens + self.max_tokens


@dataclass(frozen=True)
class ProviderStats:
    capacity: int
    in_use: int
    running: int
    waiting: int


class CapacityError(Exception):
    status = 429


@dataclass(eq=False)
class _Waiter:
    est: int
    admitted: asyncio.Future[None]


class MockProvider:
    """Streaming mock model. Capacity is private; callers only see latency and 429s."""

    def __init__(
        self,
        spec: ModelSpec,
        clock: Clock,
        *,
        max_queue: int = DEFAULT_MAX_QUEUE,
        output_tokens: Callable[[ProviderRequest], int] | None = None,
        seed: int = 0,
    ) -> None:
        self._spec = spec
        self._clock = clock
        self._max_queue = max_queue
        self._capacity = spec.capacity
        self._in_use = 0
        self._running = 0
        self._queue: deque[_Waiter] = deque()
        if output_tokens is None:
            rng = random.Random(seed)
            output_tokens = lambda _req: rng.randint(MIN_OUTPUT_TOKENS, MAX_OUTPUT_TOKENS)
        self._output_tokens = output_tokens

    async def stream(self, req: ProviderRequest) -> AsyncIterator[str]:
        est = req.est_tokens
        await self._acquire(est)
        try:
            await self._clock.sleep(self._spec.ttft_base)
            n = min(self._output_tokens(req), req.max_tokens)
            for i in range(n):
                if i:
                    await self._clock.sleep(self._spec.per_token)
                yield "tok"
        finally:
            self._release(est)

    def set_capacity(self, tokens: int) -> None:
        self._capacity = tokens
        self._drain()

    def stats(self) -> ProviderStats:
        return ProviderStats(self._capacity, self._in_use, self._running, len(self._queue))

    def _fits(self, est: int) -> bool:
        # An idle provider admits anything, so a call bigger than capacity runs alone.
        return self._in_use == 0 or self._in_use + est <= self._capacity

    def _admit(self, est: int) -> None:
        self._in_use += est
        self._running += 1

    def _release(self, est: int) -> None:
        self._in_use -= est
        self._running -= 1
        self._drain()

    def _drain(self) -> None:
        while self._queue:
            head = self._queue[0]
            if head.admitted.done():
                self._queue.popleft()
                continue
            if not self._fits(head.est):
                return
            self._queue.popleft()
            self._admit(head.est)
            head.admitted.set_result(None)

    async def _acquire(self, est: int) -> None:
        if not self._queue and self._fits(est):
            self._admit(est)
            return
        if len(self._queue) >= self._max_queue:
            raise CapacityError(f"{self._spec.name}: wait queue full")
        waiter = _Waiter(est, asyncio.get_running_loop().create_future())
        self._queue.append(waiter)
        try:
            await waiter.admitted
        except asyncio.CancelledError:
            if waiter.admitted.done() and not waiter.admitted.cancelled():
                self._release(est)
            else:
                if waiter in self._queue:
                    self._queue.remove(waiter)
                self._drain()
            raise
