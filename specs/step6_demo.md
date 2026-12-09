# Step 6: Demo scenario
`llmgw/demo.py`: `run(strategy, cfg=DemoConfig()) → Result` on FakeClock (a driver advances virtual time); `main()` prints a report.
- Traffic, 60 s: brands A 25, B 25, C 5 req/s (Poisson, seeded), 20% VIP; candidates [large, medium, small];
  tokens = input 200–800 + max_tokens 2,000; answers 50–400 tokens.
- Incidents: 1) 10–20 s: 10% of answers 1,500–2,000 tokens (provider not overloaded).
  2) 25–35 s: large at 1/4 capacity. 3) 40–50 s: brand A × 3.
- Conversation: one brand-B conversation ($0.40, expected 3 turns), a turn every 1 s; `budget.candidates`
  picks its candidates ([] → hand off, stop); `settle` after each turn.
- Strategies: `no_control` (huge limits, no AIMD, no budget: conversation always offered all three);
  `total` / `ttft`: AIMD with that signal, start limit = model capacity; base = ttft_base (+ 400 × per_token for "total").
- Phases base 0–10, 1) 10–20, 2) 25–35, 3) 40–50, measured from start + 3 s: B VIP / normal TTFT p95,
  % on large, mean large limit, mean A tokens on large ÷ real capacity, error rate. Also spend per brand,
  the conversation's model by turn. `DemoConfig(duration, rate_scale, seed, …)`: tests scale rates and capacities.
Tests: B VIP lower in 2 and 3; "ttft" keeps the limit in 1, "total" below "ttft" there; A holds less of large;
conversation large first, then cheaper, then hand off, within budget; no_control overspends.
The CLI also reports expected relationships, observed metrics, and PASS/FAIL for the three
incidents and the conversation scenario. Exit with status 1 if any scenario check fails.
