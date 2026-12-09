# Step 2: Mock streaming provider
One fake model. Real capacity (tokens in flight) is hidden from the gateway.
- `call(tokens, output_tokens, on_first_token)`: reserves `tokens` until the last output token.
- Over capacity → wait; if `capacity` tokens are already waiting → 429 at once.
- First token after wait + base latency × jitter (0.8–1.2); then `output_tokens` × per_token.
- A call bigger than the whole capacity runs alone. Capacity settable at runtime.
- Model numbers in DEFAULT_MODELS (see AGENTS.md). Tests use tiny latencies, jitter 1.0.
Tests: under / over / way over capacity, big call runs alone, capacity change,
long answer has normal TTFT, waiting shows up in TTFT, no leaks on cancel.
