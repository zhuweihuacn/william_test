from __future__ import annotations

import asyncio
import heapq
import itertools
import time
from typing import Protocol

_SETTLE_ROUNDS = 10


class Clock(Protocol):
    def now(self) -> float: ...

    async def sleep(self, dt: float) -> None: ...


class RealClock:
    def now(self) -> float:
        return time.monotonic()

    async def sleep(self, dt: float) -> None:
        await asyncio.sleep(dt)


class FakeClock:
    """Virtual time. Only `advance` moves it; sleepers wake in deadline order."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start
        self._timers: list[tuple[float, int, asyncio.Future[None]]] = []
        self._seq = itertools.count()

    def now(self) -> float:
        return self._now

    async def sleep(self, dt: float) -> None:
        if dt <= 0:
            await asyncio.sleep(0)
            return
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        heapq.heappush(self._timers, (self._now + dt, next(self._seq), fut))
        await fut

    async def advance(self, dt: float) -> None:
        target = self._now + dt
        await _settle()
        while self._timers and self._timers[0][0] <= target:
            deadline, _, fut = heapq.heappop(self._timers)
            if fut.done():
                continue
            self._now = max(self._now, deadline)
            fut.set_result(None)
            await _settle()
        self._now = target
        await _settle()


async def _settle() -> None:
    # Woken tasks can wake others (release -> admit); a few loop turns let chains finish.
    for _ in range(_SETTLE_ROUNDS):
        await asyncio.sleep(0)
