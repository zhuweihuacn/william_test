# LLM gateway: load- and tenant-aware model routing

Two parts, sharing only {candidates, priority} (plus brand and tokens):
- Caller (AI agent runtime): a per-conversation budget picks candidates = capable for
  the step ∩ affordable; nothing affordable → hand off. Settles the actual cost after.
- Gateway (routing only): first candidate with room; learns each model's limit with
  AIMD (Additive Increase, Multiplicative Decrease) on TTFT (time to first token) +
  capacity errors; reports actual usage and cost. Per-brand spend = async billing, not here.

## Models (mock; capacity hidden from the gateway)
| model  | TTFT base | per output token | capacity (tokens) | $ / 1K tokens |
|--------|-----------|------------------|-------------------|---------------|
| large  | 0.30 s    | 1.0 ms           | 120,000           | 0.020         |
| medium | 0.15 s    | 0.6 ms           | 120,000           | 0.006         |
| small  | 0.08 s    | 0.3 ms           | 240,000           | 0.001         |

## Fixed params
- tokens = input + max_tokens, reserved until the last output token
- VIP reserve 20% (normal calls use up to 80% of a limit)
- Brand share 40% of a model's limit
- Budget: allowance = remaining / turns left (≥ 1); worst cost = tokens × price; none fits →
  cheapest that fits the remaining budget; none → hand off
- AIMD: tick 0.5 s, window 3 s, ≥ 10 samples, cooldown 1 s, signal "ttft" | "total"
  overload: p95 > 1.4× base or errors > 5% → limit × 0.7
  healthy: p95 < 1.25× base and errors < 1% and rejected > 0 → +2% below 0.9× ceiling
  (+0.25% near the ceiling or before the first cut)
- Gateway: deadline 2 s to first token; retry only a 429 before any output, once

## Conventions
- Python 3.11, asyncio, pytest. No other dependencies.
- Inject the clock; tests use a fake clock, no sleep. Demo tests use a short, scaled scenario.
- Model numbers live in one place: DEFAULT_MODELS and PRICE_PER_1K in provider.py.
- Each step: read specs/stepN_*.md → tests → code. Don't change earlier steps' names.

## Built so far
- Step 1 setup: `pyproject.toml`, empty `llmgw` package, `tests/test_smoke.py`
  (async tests run via `tests/conftest.py`, no pytest plugins)
- Step 2 provider: `MockProvider(model, clock, jitter=)` with a FIFO wait queue; `call()` returns None
  or raises `CapacityError` (status 429). `cost(model, tokens)` uses PRICE_PER_1K; `llmgw.clock.FakeClock`.
- Step 3 gateway: `Gateway(providers, clock, limits).chat(...)` → `Decision` (status OK / NO_CAPACITY / TIMEOUT / 429,
  model, ttft, latency, tokens_used, cost, skipped); `pools[model]` has limit, in_flight, rejected, samples.
- Step 4 AIMD: `AimdController(pools, base_latency, AimdConfig(), clock)`; sync `tick()` (async `run()` loops it)
  prunes `pool.samples` in place, cuts/grows `pool.limit`, resets `rejected`. All params live in `AimdConfig`.
- Step 5 budget (caller side, no gateway import): `Conversation(budget, expected_turns, spent, turns)`;
  `candidates(conv, capable, tokens)` → list ([] = hand off); `settle()` adds cost, counts a turn only if status "OK".
- Step 6 demo: `run(strategy, DemoConfig(rate_scale, seed))` → `Result` (phases, spend, conversation); `main()` prints
  a report. Strategies no_control / ttft / total; phases skip AIMD's first 3 s and average limit and A's share.