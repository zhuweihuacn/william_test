from __future__ import annotations

import asyncio
import math
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

from llmgw.aimd import AimdConfig, AimdController
from llmgw.budget import Conversation, candidates, settle
from llmgw.clock import FakeClock
from llmgw.gateway import FIRST_TOKEN_DEADLINE, OK, TIMEOUT, Decision, Gateway
from llmgw.provider import DEFAULT_MODELS, JITTER_RANGE, PRICE_PER_1K, MockProvider

MODELS = ["large", "medium", "small"]
STRATEGIES = ("no_control", "ttft", "total")
PHASES = {"base": (0.0, 10.0), "1": (10.0, 20.0), "2": (25.0, 35.0), "3": (40.0, 50.0)}
UNLIMITED = 1e12
REACTION_TIME = 3.0  # skipped at the start of each phase while AIMD reacts
MIN_LIMIT_FLOOR = 3_000  # one request: input up to 800 + max_tokens 2,000


@dataclass(frozen=True)
class DemoConfig:
    duration: float = 60.0
    rate_scale: float = 1.0
    seed: int = 0
    rates: dict[str, float] = field(default_factory=lambda: {"A": 25.0, "B": 25.0, "C": 5.0})
    vip_share: float = 0.2
    input_tokens: tuple[int, int] = (200, 800)
    max_tokens: int = 2_000
    answer_tokens: tuple[int, int] = (50, 400)
    long_window: tuple[float, float] = (10.0, 20.0)
    long_share: float = 0.1
    long_tokens: tuple[int, int] = (1_500, 2_000)
    degraded_window: tuple[float, float] = (25.0, 35.0)
    degraded_factor: float = 0.25
    surge_window: tuple[float, float] = (40.0, 50.0)
    surge_brand: str = "A"
    surge_factor: float = 3.0
    conv_brand: str = "B"
    conv_budget: float = 0.40
    conv_expected_turns: int = 3
    conv_interval: float = 1.0
    step: float = 0.01
    drain: float = 5.0


@dataclass(frozen=True)
class PhaseStats:
    b_vip_p95: float
    b_normal_p95: float
    pct_large: float
    large_limit: float
    a_large_share: float
    error_rate: float


@dataclass(frozen=True)
class Result:
    strategy: str
    phases: dict[str, PhaseStats]
    spend: dict[str, float]
    conversation_models: list[str]
    conversation_spent: float
    handed_off: bool


@dataclass(frozen=True)
class ScenarioCheck:
    name: str
    expected: str
    observed: str
    passed: bool


@dataclass(frozen=True)
class _Arrival:
    start: float
    brand: str
    vip: bool
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class _Record:
    start: float
    brand: str
    vip: bool
    decision: Decision


@dataclass
class _ConversationLog:
    models: list[str] = field(default_factory=list)
    spent: float = 0.0
    handed_off: bool = False


def run(strategy: str, cfg: DemoConfig = DemoConfig()) -> Result:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
    return asyncio.run(_run(strategy, cfg))


def _in(window: tuple[float, float], t: float) -> bool:
    return window[0] <= t < window[1]


def _rate(cfg: DemoConfig, brand: str, t: float) -> float:
    rate = cfg.rates[brand] * cfg.rate_scale
    if brand == cfg.surge_brand and _in(cfg.surge_window, t):
        rate *= cfg.surge_factor
    return rate


def _answer_tokens(cfg: DemoConfig, rng: random.Random, t: float) -> int:
    if _in(cfg.long_window, t) and rng.random() < cfg.long_share:
        return rng.randint(*cfg.long_tokens)
    return rng.randint(*cfg.answer_tokens)


def _arrivals(cfg: DemoConfig, rng: random.Random) -> list[_Arrival]:
    """Poisson arrivals per brand; the surge uses thinning against the peak rate."""
    arrivals = []
    for brand in cfg.rates:
        peak = cfg.rates[brand] * cfg.rate_scale
        if brand == cfg.surge_brand:
            peak *= cfg.surge_factor
        t = 0.0
        while True:
            t += rng.expovariate(peak)
            if t >= cfg.duration:
                break
            if rng.random() * peak > _rate(cfg, brand, t):
                continue
            vip = rng.random() < cfg.vip_share
            arrivals.append(
                _Arrival(t, brand, vip, rng.randint(*cfg.input_tokens), _answer_tokens(cfg, rng, t))
            )
    arrivals.sort(key=lambda a: a.start)
    return arrivals


def _jitter(seed: int, model: str) -> Callable[[], float]:
    rng = random.Random(f"{seed}:{model}")
    return lambda: rng.uniform(*JITTER_RANGE)


def _aimd_config(strategy: str, cfg: DemoConfig) -> AimdConfig:
    default = AimdConfig()
    return replace(
        default,
        signal=strategy,
        min_limit=max(MIN_LIMIT_FLOOR, default.min_limit * cfg.rate_scale),
        min_step=default.min_step * cfg.rate_scale,
        max_limit=default.max_limit * cfg.rate_scale,
    )


def _base_latency(strategy: str, cfg: DemoConfig) -> dict[str, float]:
    base = {}
    for model in MODELS:
        spec = DEFAULT_MODELS[model]
        extra = cfg.answer_tokens[1] * spec.per_token if strategy == "total" else 0.0
        base[model] = spec.ttft_base + extra
    return base


async def _request(gw: Gateway, cfg: DemoConfig, arrival: _Arrival, records: list[_Record]) -> None:
    decision = await gw.chat(
        MODELS,
        "vip" if arrival.vip else "normal",
        arrival.brand,
        arrival.input_tokens + cfg.max_tokens,
        arrival.output_tokens,
        cfg.max_tokens,
    )
    records.append(_Record(arrival.start, arrival.brand, arrival.vip, decision))


async def _spawn(
    clock: FakeClock,
    gw: Gateway,
    cfg: DemoConfig,
    arrivals: list[_Arrival],
    records: list[_Record],
    tasks: list[asyncio.Task],
) -> None:
    for arrival in arrivals:
        await clock.sleep(arrival.start - clock.now())
        tasks.append(asyncio.create_task(_request(gw, cfg, arrival, records)))


async def _degrade(clock: FakeClock, provider: MockProvider, capacity: int, cfg: DemoConfig) -> None:
    start, end = cfg.degraded_window
    await clock.sleep(start)
    provider.set_capacity(int(capacity * cfg.degraded_factor))
    await clock.sleep(end - start)
    provider.set_capacity(capacity)


async def _conversation(
    clock: FakeClock,
    gw: Gateway,
    cfg: DemoConfig,
    turns: list[tuple[int, int]],
    budgeted: bool,
    records: list[_Record],
    log: _ConversationLog,
) -> None:
    conv = Conversation(cfg.conv_budget, cfg.conv_expected_turns)
    for k, (input_tokens, output_tokens) in enumerate(turns):
        await clock.sleep(k * cfg.conv_interval - clock.now())
        tokens = input_tokens + cfg.max_tokens
        offered = candidates(conv, MODELS, tokens) if budgeted else list(MODELS)
        if not offered:
            log.handed_off = True
            break
        start = clock.now()
        decision = await gw.chat(offered, "normal", cfg.conv_brand, tokens, output_tokens, cfg.max_tokens)
        settle(conv, decision)
        records.append(_Record(start, cfg.conv_brand, False, decision))
        if decision.status == OK and decision.model is not None:
            log.models.append(decision.model)
        log.spent = conv.spent


async def _run(strategy: str, cfg: DemoConfig) -> Result:
    rng = random.Random(cfg.seed)
    arrivals = _arrivals(cfg, rng)
    n_turns = int(cfg.duration / cfg.conv_interval)
    turns = [(rng.randint(*cfg.input_tokens), rng.randint(*cfg.answer_tokens)) for _ in range(n_turns)]

    clock = FakeClock()
    capacity = {m: int(DEFAULT_MODELS[m].capacity * cfg.rate_scale) for m in MODELS}
    providers = {
        m: MockProvider(replace(DEFAULT_MODELS[m], capacity=capacity[m]), clock, jitter=_jitter(cfg.seed, m))
        for m in MODELS
    }
    controlled = strategy != "no_control"
    limits = {m: float(capacity[m]) if controlled else UNLIMITED for m in MODELS}
    gw = Gateway(providers, clock, limits)

    records: list[_Record] = []
    requests: list[asyncio.Task] = []
    log = _ConversationLog()
    background = [
        asyncio.create_task(_spawn(clock, gw, cfg, arrivals, records, requests)),
        asyncio.create_task(_degrade(clock, providers["large"], capacity["large"], cfg)),
        asyncio.create_task(_conversation(clock, gw, cfg, turns, controlled, records, log)),
    ]
    if controlled:
        aimd = AimdController(gw.pools, _base_latency(strategy, cfg), _aimd_config(strategy, cfg), clock)
        background.append(asyncio.create_task(aimd.run()))

    def real_large_capacity(t: float) -> float:
        factor = cfg.degraded_factor if _in(cfg.degraded_window, t) else 1.0
        return capacity["large"] * factor

    timeline: list[tuple[float, float, float]] = []  # (t, large limit, A's share of real capacity)
    large = gw.pools["large"]
    end = cfg.duration + cfg.drain
    while clock.now() < end:
        await clock.advance(cfg.step)
        t = clock.now()
        share = large.brand_in_flight.get(cfg.surge_brand, 0) / real_large_capacity(t)
        timeline.append((t, large.limit, share))

    pending = background + requests
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)

    spend: dict[str, float] = {brand: 0.0 for brand in cfg.rates}
    for record in records:
        spend[record.brand] += record.decision.cost
    return Result(
        strategy=strategy,
        phases={name: _phase(window, records, timeline) for name, window in PHASES.items()},
        spend=spend,
        conversation_models=log.models,
        conversation_spent=log.spent,
        handed_off=log.handed_off,
    )


def _ttft_or_deadline(decision: Decision) -> float | None:
    if decision.status == OK:
        return decision.ttft
    if decision.status == TIMEOUT:
        return FIRST_TOKEN_DEADLINE
    return None


def _p95(values: list[float]) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _phase(
    window: tuple[float, float],
    records: list[_Record],
    timeline: list[tuple[float, float, float]],
) -> PhaseStats:
    window = (window[0] + REACTION_TIME, window[1])
    inside = [r for r in records if _in(window, r.start)]

    def b_p95(vip: bool) -> float:
        values = [_ttft_or_deadline(r.decision) for r in inside if r.brand == "B" and r.vip == vip]
        return _p95([v for v in values if v is not None])

    ok = [r for r in inside if r.decision.status == OK]
    pct_large = 100.0 * sum(r.decision.model == "large" for r in ok) / len(ok) if ok else math.nan
    errors = sum(r.decision.status != OK for r in inside) / len(inside) if inside else math.nan
    steps = [s for s in timeline if _in(window, s[0])]
    limit = _mean([s[1] for s in steps])
    a_share = _mean([s[2] for s in steps])
    return PhaseStats(b_p95(True), b_p95(False), pct_large, limit, a_share, errors)


def format_report(result: Result) -> str:
    lines = [
        f"== {result.strategy} ==",
        f"{'phase':<6}{'B vip p95':>11}{'B norm p95':>12}{'% large':>9}{'large limit':>13}"
        f"{'A/large cap':>13}{'errors':>8}",
    ]
    for name, p in result.phases.items():
        lines.append(
            f"{name:<6}{p.b_vip_p95:>10.3f}s{p.b_normal_p95:>11.3f}s{p.pct_large:>8.1f}%"
            f"{p.large_limit:>13,.0f}{p.a_large_share:>13.2f}{100 * p.error_rate:>7.1f}%"
        )
    spend = ", ".join(f"{brand} ${amount:.2f}" for brand, amount in result.spend.items())
    lines.append(f"spend: {spend}")
    models = " ".join(m[0].upper() for m in result.conversation_models)
    ending = "handed off" if result.handed_off else "still going"
    lines.append(
        f"conversation: ${result.conversation_spent:.3f} over {len(result.conversation_models)} turns, "
        f"{ending}: {models}"
    )
    return "\n".join(lines)


def scenario_checks(results: Mapping[str, Result], budget: float) -> tuple[ScenarioCheck, ...]:
    uncontrolled, ttft, total = (results[s] for s in STRATEGIES)
    normal_limit = ttft.phases["base"].large_limit
    ttft_long_limit = ttft.phases["1"].large_limit
    total_long_limit = total.phases["1"].large_limit
    ttft_degraded, uncontrolled_degraded = ttft.phases["2"], uncontrolled.phases["2"]
    ttft_surge, uncontrolled_surge = ttft.phases["3"], uncontrolled.phases["3"]
    models = ttft.conversation_models
    model_path = f"{models[0]} -> {models[-1]}" if models else "no successful turns"
    return (
        ScenarioCheck(
            "1. Long answers (10–20s)",
            "TTFT keeps >=95% of its baseline large limit; total chooses a lower limit.",
            f"Mean large limit: TTFT baseline {normal_limit:,.0f}, during long answers "
            f"TTFT {ttft_long_limit:,.0f} vs total {total_long_limit:,.0f} tokens.",
            ttft_long_limit >= 0.95 * normal_limit and total_long_limit < ttft_long_limit,
        ),
        ScenarioCheck(
            "2. Capacity loss (25–35s)",
            "With large at 25% capacity, TTFT control lowers B VIP p95 vs no control.",
            f"B VIP p95: {ttft_degraded.b_vip_p95:.3f}s (TTFT) "
            f"vs {uncontrolled_degraded.b_vip_p95:.3f}s (no control).",
            ttft_degraded.b_vip_p95 < uncontrolled_degraded.b_vip_p95,
        ),
        ScenarioCheck(
            "3. Tenant surge (40–50s)",
            "When A's traffic triples, TTFT control reduces both A's share of large "
            "and B VIP p95 vs no control.",
            f"A's reservations / real large capacity: {ttft_surge.a_large_share:.2f}x "
            f"vs {uncontrolled_surge.a_large_share:.2f}x; B VIP p95: {ttft_surge.b_vip_p95:.3f}s "
            f"vs {uncontrolled_surge.b_vip_p95:.3f}s (TTFT vs no control).",
            ttft_surge.a_large_share < uncontrolled_surge.a_large_share
            and ttft_surge.b_vip_p95 < uncontrolled_surge.b_vip_p95,
        ),
        ScenarioCheck(
            "4. Conversation budget",
            f"TTFT starts on large, ends on a cheaper model, and hands off by ${budget:.2f}; "
            "no control overspends without handing off.",
            f"TTFT: {model_path}, ${ttft.conversation_spent:.3f}, handoff={ttft.handed_off}; "
            f"no control: ${uncontrolled.conversation_spent:.3f}, handoff={uncontrolled.handed_off}.",
            bool(models)
            and models[0] == "large"
            and PRICE_PER_1K[models[-1]] < PRICE_PER_1K["large"]
            and ttft.handed_off
            and ttft.conversation_spent <= budget
            and not uncontrolled.handed_off
            and uncontrolled.conversation_spent > budget,
        ),
    )


def main() -> int:
    cfg = DemoConfig()
    results = {strategy: run(strategy, cfg) for strategy in STRATEGIES}
    for result in results.values():
        print(format_report(result))
        print()

    checks = scenario_checks(results, cfg.conv_budget)
    print("== Scenario checks ==")
    for check in checks:
        print(f"[{'PASS' if check.passed else 'FAIL'}] {check.name}")
        print(f"  Expected: {check.expected}")
        print(f"  Observed: {check.observed}")
    return 0 if all(check.passed for check in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
