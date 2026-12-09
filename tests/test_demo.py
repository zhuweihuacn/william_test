from __future__ import annotations

from dataclasses import replace

import pytest

from llmgw import demo
from llmgw.demo import DemoConfig, Result, run, scenario_checks
from llmgw.provider import PRICE_PER_1K

CFG = DemoConfig(rate_scale=0.5, seed=7)
STRATEGIES = ("no_control", "ttft", "total")
BUDGET = 0.40


@pytest.fixture(scope="module")
def results() -> dict[str, Result]:
    return {strategy: run(strategy, CFG) for strategy in STRATEGIES}


def test_b_vip_ttft_lower_than_no_control_in_incidents_2_and_3(results) -> None:
    for phase in ("2", "3"):
        controlled = results["ttft"].phases[phase].b_vip_p95
        uncontrolled = results["no_control"].phases[phase].b_vip_p95
        assert controlled < uncontrolled, phase


def test_long_answers_keep_limit_with_ttft_but_cut_it_with_total(results) -> None:
    ttft, total = results["ttft"].phases, results["total"].phases
    assert ttft["1"].large_limit >= 0.95 * ttft["base"].large_limit
    assert total["1"].large_limit < ttft["1"].large_limit


def test_brand_a_holds_less_of_large_during_its_surge(results) -> None:
    controlled = results["ttft"].phases["3"].a_large_share
    uncontrolled = results["no_control"].phases["3"].a_large_share
    assert controlled < uncontrolled


def test_conversation_goes_large_then_cheaper_then_hands_off_within_budget(results) -> None:
    result = results["ttft"]
    models = result.conversation_models
    assert models[0] == "large"
    assert PRICE_PER_1K[models[-1]] < PRICE_PER_1K["large"]
    assert result.handed_off
    assert result.conversation_spent <= BUDGET


def test_no_control_overspends_the_conversation_budget(results) -> None:
    result = results["no_control"]
    assert not result.handed_off
    assert result.conversation_spent > BUDGET


def test_scenario_checks_pass_for_the_scaled_demo(results) -> None:
    checks = scenario_checks(results, CFG.conv_budget)
    assert len(checks) == 4
    assert all(check.passed for check in checks)


def test_demo_reports_failures_and_exits_nonzero(results, monkeypatch, capsys) -> None:
    ttft = results["ttft"]
    # Make the controlled system match the baseline during the capacity loss
    # and remove the conversation's successful turns.
    baseline = results["no_control"].phases["2"].b_vip_p95
    degraded = replace(ttft.phases["2"], b_vip_p95=baseline)
    broken = {
        **results,
        "ttft": replace(ttft, phases={**ttft.phases, "2": degraded}, conversation_models=[]),
    }
    monkeypatch.setattr(demo, "run", lambda strategy, cfg: broken[strategy])

    assert demo.main() == 1
    output = capsys.readouterr().out
    assert "[PASS] 1. Long answers" in output
    assert "[FAIL] 2. Capacity loss" in output
    assert "[PASS] 3. Tenant surge" in output
    assert "[FAIL] 4. Conversation budget" in output
    assert "Expected:" in output
    assert "Observed:" in output
