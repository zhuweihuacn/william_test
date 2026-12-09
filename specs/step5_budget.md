# Step 5: Per-conversation budget (caller side)
`llmgw/budget.py`, in the caller (AI agent runtime), not the gateway. Imports `cost` from provider; never the gateway.
`Conversation(budget, expected_turns, spent=0, turns=0)` (mutable dataclass);
`candidates(conv, capable, tokens) → list[str]`; `settle(conv, decision)` (any object with `.cost`).
- allowance = (budget − spent) / max(1, expected_turns − turns).
- Offer capable models (best first, order kept) whose worst cost = `cost(model, tokens)` ≤ allowance.
- None fits → [cheapest capable model whose worst cost ≤ remaining budget]; none → [] = hand off.
- Only models in `capable` are ever offered: a step that needs "large" (e.g. refund) never gets "small".
- settle: spent += decision.cost; turns += 1 (every finished turn, also when cost is 0).
Tests: plenty / tight / over pace / step rule kept (refund never small) / hand off / settle.
