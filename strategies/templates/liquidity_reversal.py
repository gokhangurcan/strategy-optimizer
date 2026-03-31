"""Liquidity reversal strategy template definition."""

from __future__ import annotations

from strategies.models import ExitRule, RuleCondition, RuleSet, StrategyTemplate


def build_template() -> StrategyTemplate:
    """Create liquidity sweep reversal template."""

    return StrategyTemplate(
        family="liquidity_reversal",
        template_name="liquidity_reversal_v1",
        components=("direction", "entry", "filters", "risk"),
        params={
            "pivot_strength": [3, 5],
            "rsi_len": [14, 21],
            "rsi_min": [30.0, 35.0, 40.0, 45.0, 50.0],
            "atr_len": [14, 21],
            "stop_buffer_pct": [0.0008, 0.0010, 0.0015, 0.0020, 0.0030],
            "tp_rr": [0.8, 1.0, 1.5, 2.0, 2.5, 3.0],
        },
        direction_rules=RuleSet(
            logic="any",
            conditions=(
                RuleCondition(left="choch_bull_close_ps{pivot_strength}", operator="eq", right=1.0),
                RuleCondition(left="structure_bias_close_ps{pivot_strength}", operator="eq", right=1.0),
            ),
            name="bullish_sweep_direction",
        ),
        entry_rules=RuleSet(
            logic="any",
            conditions=(
                RuleCondition(left="liq_sweep_low_ps{pivot_strength}_tol_0p001", operator="eq", right=1.0),
                RuleCondition(left="choch_bull_close_ps{pivot_strength}", operator="eq", right=1.0),
            ),
            name="reversal_entry",
        ),
        filter_rules=RuleSet(
            logic="all",
            conditions=(
                RuleCondition(left="rsi_{rsi_len}", operator="gt", right="rsi_min"),
                RuleCondition(left="atr_{atr_len}", operator="gt", right=0.0),
            ),
            name="momentum_volatility_filter",
        ),
        stop_rule=ExitRule(rule_type="fixed_pct", params={"pct_param": "stop_buffer_pct"}),
        take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr_param": "tp_rr"}),
        backtest_settings={"allow_short": False, "max_holding_bars": 60},
        description="Reversal after liquidity sweep and structure shift.",
        tags=("liquidity", "reversal"),
    )
