# LLM Gateway Demo Results

All four checks passed in the default simulation. The `ttft` strategy preserved the `large` admission limit when answers got longer and reduced brand B's VIP first-token latency during a capacity drop and a tenant surge. Separately, the budget scenario showed that the caller could switch to cheaper models and hand off before overspending.

## Reproduce the chart data

Run this command from the repository root with Python 3.11 or newer:

```sh
python3 -m llmgw.demo
```

The command prints the source data using the default configuration (`seed=0`, `rate_scale=1.0`). It does **not** generate image files. The charts below are Mermaid blocks populated from that output and rendered when you open this file on GitHub or in a Mermaid-enabled Markdown preview. Rerunning the demo does not update the embedded values.

To match each chart to the output: chart 1 uses `large limit` from `base` and phase `1` (converted to thousands of tokens); chart 2 uses `B vip p95` from phase `2` (converted from seconds to milliseconds); chart 3 uses `A/large cap` from phase `3`; chart 4 uses spend from the `conversation:` lines and the $0.40 budget printed in scenario 4's `Expected` line.

## How to read the results

All three strategies use the same pre-generated background traffic over 60 simulated seconds:

- `no_control`: Gateway admission limits are effectively unlimited, AIMD is off, and the caller does not filter candidates by conversation budget.
- `ttft`: AIMD adjusts limits using time to first token (TTFT) and the upstream error rate. The caller enforces the conversation budget.
- `total`: Same controls as `ttft`, but AIMD uses full attempt duration instead of TTFT.

The baseline is 0–10 seconds, and the three incidents run at 10–20, 25–35, and 40–50 seconds. AIMD is not reset between phases. Phase metrics skip the first three seconds, so they show performance after the controller has had time to react, not the initial spike. All latency figures below are first-token p95 for brand B's VIP requests. First-token timeouts count as two seconds in p95; other failures appear in the report's `errors` column.

## 1. Longer answers without a capacity drop

**Expected:** With 10% of background answers growing from 50–400 tokens to 1,500–2,000, `ttft` should retain at least 95% of its baseline mean `large` limit. `total` should use a lower limit than `ttft` during this phase.

```mermaid
xychart-beta
    title "Mean large admission limit"
    x-axis ["TTFT baseline", "TTFT long answers", "Total long answers"]
    y-axis "Thousands of tokens" 0 --> 160
    bar [127.571, 135.927, 92.236]
```

**Observed:** The `ttft` limit rose from **127,571** to **135,927 tokens**, while `total` fell to **92,236 tokens** from the same baseline. Longer answers add generation time **after** the first token, and `total` includes that time in its overload signal. During this phase, **94.7%** of successful requests ran on `large` under `ttft`, versus **72.9%** under `total`. This measures routing, not answer quality.

## 2. `large` drops to one-quarter capacity

**Expected:** When actual `large` capacity falls from 120,000 to 30,000 tokens, `ttft` should keep brand B's VIP p95 below `no_control`.

```mermaid
xychart-beta
    title "Brand B VIP first-token p95 during capacity loss"
    x-axis ["No control", "TTFT", "Total"]
    y-axis "Milliseconds" 0 --> 1000
    bar [872, 568, 638]
```

**Observed:** VIP p95 was **568 ms** with `ttft`, **872 ms** without control, and **638 ms** with `total`. The gateway cannot see the capacity drop directly; it gets feedback from longer waits, upstream 429s, or timeouts. Lowering its admission limit makes later requests more likely to route elsewhere before joining the `large` provider queue. All three strategies reported **0%** final request errors in this phase, but their first-token latencies differed.

## 3. Brand A's traffic surges

**Expected:** When A's traffic rises from 25 to 75 requests per second, `ttft` should reduce both A's share of `large` capacity and B's VIP p95 compared with no control.

```mermaid
xychart-beta
    title "Brand A reservations relative to large capacity"
    x-axis ["No control", "TTFT", "Total"]
    y-axis "Ratio (1.0 = full capacity)" 0 --> 1.6
    bar [1.38, 0.15, 0.23]
```

**Observed:** A's `large` reservations fell from **1.38×** actual capacity without control to **0.15×** under `ttft`. B's VIP p95 fell from **857 ms** to **352 ms**. `total` also reduced B's p95, to **344 ms**; the check compares `ttft` with no control, not with `total` on every metric. Reservations include requests still queued at the provider, so they can exceed actual capacity. This result reflects both the gateway limit and the per-brand quota, and the phase inherits limits adjusted during the earlier capacity drop.

## 4. A $0.40 conversation budget

**Expected:** With `ttft` and budgeting enabled, the conversation should start on `large`, move to a cheaper model, and hand off while still within budget. The unbudgeted conversation should overspend without handing off.

```mermaid
xychart-beta
    title "Conversation spend (line marks the budget)"
    x-axis ["No control", "TTFT", "Total"]
    y-axis "USD" 0 --> 1
    bar [0.880, 0.397, 0.398]
    line [0.400, 0.400, 0.400]
```

**Observed:** `ttft` started on `large`, ended on `small`, and handed off after **47 turns** at **$0.397**. `total` handed off after **55 turns** at **$0.398**. `no_control` spent **$0.880** over **60 turns**, all on `large`, without handing off. This demonstrates the caller's budget policy: filter candidates by worst-case cost before each turn, then settle the actual cost afterward. More completed turns do not mean better answers.

## What these results establish

The four `PASS` results verify the expected relationships for a fixed simulation, not a production SLA. Because `no_control` turns off several mechanisms at once, differences against it cannot be attributed to AIMD alone. Scenario 1 is the most direct comparison between control signals: using TTFT avoids treating longer output by itself as queue congestion. See [DESIGN.md](DESIGN.md#6-simulation-democonfig-and-result) for the implementation and measurement flow, and [tests/test_demo.py](tests/test_demo.py) for the regression checks.
