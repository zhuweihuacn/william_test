from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from llmgw.clock import Clock
from llmgw.provider import CapacityError, cost

OK = "OK"
NO_CAPACITY = "NO_CAPACITY"
TIMEOUT = "TIMEOUT"
RATE_LIMITED = "429"

FIRST_TOKEN_DEADLINE = 2.0
NORMAL_SHARE = 0.8
BRAND_SHARE = 0.4


class Provider(Protocol):
    async def call(self, tokens: int, output_tokens: int, on_first_token) -> None: ...


@dataclass(frozen=True)
class Sample:
    finish: float
    total: float
    ttft: float | None
    ok: bool


@dataclass
class Pool:
    limit: float
    in_flight: int = 0
    brand_in_flight: dict[str, int] = field(default_factory=dict)
    rejected: int = 0
    samples: list[Sample] = field(default_factory=list)


@dataclass(frozen=True)
class Decision:
    status: str
    model: str | None
    ttft: float | None
    latency: float
    tokens_used: int
    cost: float
    skipped: list[tuple[str, str]]


class _Rejected(Exception):
    pass


class Gateway:
    """Routing only: first candidate with room. No budget, no queue."""

    def __init__(
        self, providers: Mapping[str, Provider], clock: Clock, limits: Mapping[str, float]
    ) -> None:
        self._providers = providers
        self._clock = clock
        self.pools = {model: Pool(limit) for model, limit in limits.items()}

    async def chat(
        self,
        candidates: Sequence[str],
        priority: str,
        brand: str,
        tokens: int,
        output_tokens: int,
        max_tokens: int,
    ) -> Decision:
        start = self._clock.now()
        skipped: list[tuple[str, str]] = []
        remaining = list(candidates)
        rejected_by: str | None = None
        while True:
            model = self._pick(remaining, priority, brand, tokens, skipped)
            if model is None:
                if rejected_by is not None:
                    return self._decision(RATE_LIMITED, rejected_by, None, start, 0, skipped)
                return self._decision(NO_CAPACITY, None, None, start, 0, skipped)
            try:
                first = await self._attempt(model, brand, tokens, output_tokens)
            except _Rejected:
                if rejected_by is not None:
                    return self._decision(RATE_LIMITED, model, None, start, 0, skipped)
                rejected_by = model
                remaining = remaining[remaining.index(model) + 1:]
                continue
            if first is None:
                return self._decision(TIMEOUT, model, None, start, 0, skipped)
            used = tokens - max_tokens + output_tokens
            return self._decision(OK, model, first - start, start, used, skipped)

    def _pick(
        self,
        candidates: Sequence[str],
        priority: str,
        brand: str,
        tokens: int,
        skipped: list[tuple[str, str]],
    ) -> str | None:
        share = 1.0 if priority == "vip" else NORMAL_SHARE
        for model in candidates:
            pool = self.pools[model]
            if pool.in_flight + tokens > pool.limit * share:
                reason = "full"
            elif pool.brand_in_flight.get(brand, 0) + tokens > pool.limit * BRAND_SHARE:
                reason = "brand_share"
            else:
                return model
            pool.rejected += 1
            skipped.append((model, reason))
        return None

    async def _attempt(
        self, model: str, brand: str, tokens: int, output_tokens: int
    ) -> float | None:
        """Run one provider call. Returns first-token time, None on timeout; raises _Rejected on 429."""
        pool = self.pools[model]
        pool.in_flight += tokens
        pool.brand_in_flight[brand] = pool.brand_in_flight.get(brand, 0) + tokens
        loop = asyncio.get_running_loop()
        first_token: asyncio.Future[float] = loop.create_future()

        def on_first_token() -> None:
            if not first_token.done():
                first_token.set_result(self._clock.now())

        attempt_start = self._clock.now()
        call = asyncio.create_task(
            self._providers[model].call(tokens, output_tokens, on_first_token)
        )
        deadline = asyncio.create_task(self._clock.sleep(FIRST_TOKEN_DEADLINE))
        try:
            await asyncio.wait({call, first_token, deadline}, return_when=asyncio.FIRST_COMPLETED)
            if first_token.done():
                deadline.cancel()
                await call
                self._sample(pool, attempt_start, first_token.result() - attempt_start, True)
                return first_token.result()
            if call.done():
                deadline.cancel()
                exc = call.exception()
                if isinstance(exc, CapacityError):
                    self._sample(pool, attempt_start, None, False)
                    raise _Rejected from exc
                if exc is not None:
                    raise exc
                self._sample(pool, attempt_start, None, True)
                return self._clock.now()
            call.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await call
            self._sample(pool, attempt_start, None, False)
            return None
        finally:
            call.cancel()
            deadline.cancel()
            pool.in_flight -= tokens
            pool.brand_in_flight[brand] -= tokens
            if not pool.brand_in_flight[brand]:
                del pool.brand_in_flight[brand]

    def _sample(self, pool: Pool, attempt_start: float, ttft: float | None, ok: bool) -> None:
        now = self._clock.now()
        pool.samples.append(Sample(now, now - attempt_start, ttft, ok))

    def _decision(
        self,
        status: str,
        model: str | None,
        ttft: float | None,
        start: float,
        used: int,
        skipped: list[tuple[str, str]],
    ) -> Decision:
        price = cost(model, used) if status == OK and model is not None else 0.0
        return Decision(status, model, ttft, self._clock.now() - start, used, price, skipped)
