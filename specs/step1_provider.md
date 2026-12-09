# Step 1: Provider (streaming mock model)

A mock LLM endpoint per model. It streams tokens, enforces a capacity
counted in tokens, and keeps that capacity hidden from the gateway: the
gateway only sees latency and 429s.

## Files
- `llmgw/clock.py`: `Clock` protocol, `RealClock`, `FakeClock`
- `llmgw/models.py`: `ModelSpec`, `DEFAULT_MODELS`, `PRICE_PER_1K`, `DEFAULT_MAX_QUEUE`
- `llmgw/provider.py`: `ProviderRequest`, `CapacityError`, `MockProvider`
- `tests/test_provider.py`

## Clock
- `now() -> float` (seconds) and `async sleep(dt)`.
- `FakeClock`: virtual time starting at 0. `sleep` parks until the clock
  reaches `now + dt`. `await advance(dt)` moves time forward, waking
  sleepers in deadline order and letting woken tasks run before the next
  deadline. Tests never call `asyncio.sleep` with a real delay.

## Models
`ModelSpec(name, ttft_base, per_token, capacity, price_per_1k)` with the
numbers from `Agents.MD`. `DEFAULT_MODELS: dict[str, ModelSpec]` and
`PRICE_PER_1K: dict[str, float]` are the only place these numbers live.
`DEFAULT_MAX_QUEUE = 16` (waiting calls per model).

## API
```python
ProviderRequest(input_tokens: int, max_tokens: int)
    est_tokens = input_tokens + max_tokens

MockProvider(spec, clock, *, max_queue=DEFAULT_MAX_QUEUE, output_tokens=None)
    stream(req) -> AsyncIterator[str]   # yields one item per output token
    set_capacity(tokens: int) -> None   # runtime change
    stats() -> ProviderStats            # tests only: in_use, running, waiting, capacity
```
- `output_tokens`: injectable `Callable[[ProviderRequest], int]`. Default
  draws uniformly from 50–1,500 with a seeded `random.Random`. The result is
  capped at `max_tokens`.
- `capacity` is private. The gateway must use only `stream()`. `stats()`
  is for tests.
- `CapacityError` (status 429) is raised from the first `__anext__()`,
  before any token is yielded.

## Admission
- A call reserves `est_tokens` from admission until its stream ends.
- **Fits:** `in_use + est_tokens <= capacity` and nobody is waiting, so it
  is admitted now.
- **Over capacity:** the call joins a FIFO wait queue.
- **Queue full:** if `waiting >= max_queue`, the provider raises
  `CapacityError` at once without waiting or advancing time.
- **Strict FIFO:** a later small call never jumps ahead of a waiting head.
  This lets a big call at the head get admitted eventually.
- **Bigger than capacity:** if `est_tokens > capacity`, the call is admitted
  only when `in_use == 0`, so it runs alone. While it runs, every other call
  waits.
- After any release or capacity change, admit from the head of the queue
  while the head fits.

## Timing
- `t0` is when `stream()` is first iterated. `wait` is the time until
  admission.
- The first token arrives at `t0 + wait + ttft_base`.
- Each later token arrives `per_token` after the previous one.
- TTFT does not depend on output length. Total time is
  `wait + ttft_base + (n - 1) * per_token`.

## Capacity change
- `set_capacity(n)` takes effect immediately.
- If capacity goes up, admit waiters that now fit.
- If capacity goes down, in-flight calls keep running, but new admissions
  wait until `in_use` fits under the new capacity. Oversized calls still use
  the run-alone rule.

## Cancel and cleanup
- A call cancelled while waiting leaves the queue and reserves nothing.
- A call cancelled while streaming, or whose consumer stops early and calls
  `aclose()`, releases its tokens.
- Release is done in a `finally` block and happens exactly once. It wakes
  the queue in both cases.
- After all calls finish or are cancelled, `in_use == 0`, `running == 0`,
  and `waiting == 0`.

## Tests (FakeClock, `large` spec unless noted)
1. **Under capacity:** 3 calls with `est=5,000` run concurrently. Each TTFT
   is exactly 0.30 s.
2. **Over capacity:** 7 calls with `est=5,000` against capacity 30,000.
   Six run, the seventh waits. Its TTFT is 0.30 s plus the time until the
   first release.
3. **Way over capacity:** `max_queue=2`, capacity 10,000, and 5 calls with
   `est=10,000`. One runs, two wait, and two get `CapacityError` at t=0.
4. **Bigger than capacity runs alone:** a call with `est=40,000` arrives
   behind a running call. It waits until `in_use == 0`, then runs with
   `running == 1`. A small call behind it waits until it finishes.
5. **Capacity change:** a waiter is admitted right after
   `set_capacity(higher)`. After `set_capacity(lower)`, running calls
   finish and new calls wait.
6. **Long answer does not slow TTFT:** 50-token and 1,500-token answers both
   reach TTFT at 0.30 s. Their totals differ by `1,450 * per_token`.
7. **No leaks on cancel:** cancel one waiter, one streaming call, and one
   consumer that breaks early. Then `stats()` shows zero in use, running,
   and waiting, and the next waiter is admitted.
