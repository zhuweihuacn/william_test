# Step 4: AIMD limit controller
`AimdController(pools, base_latency, config, clock)`; `tick()` every 0.5 s; `AimdConfig` defaults = AGENTS.md params.
- `config.signal` "ttft" or "total": which `Sample` field the p95 uses (ok samples only); errors = not-ok / all.
- Keep samples finished within the window that started after the last cut (finish − total ≥ cut time);
  drop the rest from `pool.samples`.
- < 10 samples → no change.
- Overload (p95 > 1.4× base or errors > 5%) → limit × 0.7, at most once per cooldown;
  remember ceiling = limit before the cut.
- Healthy (p95 < 1.25× base, errors < 1%, rejected > 0) → +2% only if a ceiling exists and limit < 0.9 × ceiling,
  else +0.25% (no ceiling yet, or near it); step ≥ `min_step`; keep within [`min_limit`, `max_limit`].
- No ok samples → no p95; judge on errors only.
- Otherwise hold. Reset `rejected` to 0 every tick.
Tests (FakeClock, samples added by hand): too few / cut / cooldown / hold / no demand / +2% /
near ceiling / bounds / old samples ignored / 0.25% errors still grows / long answers cut only with "total".
