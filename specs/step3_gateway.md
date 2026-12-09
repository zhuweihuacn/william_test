# Step 3: Gateway (routing only)
`Gateway(providers, clock, limits)`; `await chat(candidates, priority, brand, tokens, output_tokens, max_tokens) → Decision`.
One pool per model: limit, in-flight tokens (total and per brand), rejected count, samples.
- First candidate with room, counting tokens: normal ≤ 80% of limit, "vip" ≤ 100%.
- One brand ≤ 40% of a limit. Skipped pool: reason "full" / "brand_share", rejected += 1.
- None has room → NO_CAPACITY, no provider called, no queue. Never a model outside candidates.
- Deadline 2 s covers the first token only, timed with the injected clock (race clock.sleep,
  not asyncio.wait_for). No first token → cancel the call, TIMEOUT, no retry.
- CapacityError (429) before any output → next candidate with room, once; not retried → status "429".
- Release tokens on every path. Each finished call adds a sample (finish, total, ttft, ok);
  a call the caller cancels adds none.
- Routing only, no budget. Decision: status (OK / NO_CAPACITY / TIMEOUT / 429), model, ttft, latency,
  tokens used (tokens − max_tokens + output_tokens), cost via `cost()` (0 unless OK), skipped reasons.
Tests: one per rule.
