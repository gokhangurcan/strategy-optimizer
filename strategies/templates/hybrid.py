"""Hybrid strategy template definition."""

from __future__ import annotations

from strategies.models import ExitRule, RuleCondition, RuleSet, StrategyTemplate


def build_template() -> StrategyTemplate:
    """Create hybrid template combining trend and liquidity conditions."""

    return StrategyTemplate(
        family="hybrid",
        template_name="hybrid_v1",
        components=("direction", "entry", "filters", "risk"),
        params={
            "ema_fast": [9, 12, 20],
            "ema_slow": [34, 50, 89],
            "rsi_len": [14, 21],
            "min_rsi": [40.0, 45.0, 50.0, 55.0, 60.0],
            "atr_len": [14, 21],
            "pivot_strength": [3, 5],
            "stop_atr_mult": [0.8, 1.0, 1.5, 2.0, 2.5],
            "tp_rr": [1.0, 1.5, 2.0, 3.0, 4.0],
        },
        direction_rules=RuleSet(
            logic="all",
            conditions=(
                RuleCondition(left="ema_{ema_fast}", operator="gt", right="ema_{ema_slow}"),
                RuleCondition(left="structure_bias_close_ps{pivot_strength}", operator="gte", right=0.0),
            ),
            name="hybrid_direction",
        ),
        entry_rules=RuleSet(
            logic="any",
            conditions=(
                RuleCondition(left="bos_bull_close_ps{pivot_strength}", operator="eq", right=1.0),
                RuleCondition(left="liq_sweep_low_ps{pivot_strength}_tol_0p001", operator="eq", right=1.0),
            ),
            name="hybrid_entry",
        ),
        filter_rules=RuleSet(
            logic="all",
            conditions=(
                RuleCondition(left="fvg_bull_mg_0_mr_0", operator="eq", right=1.0),
                RuleCondition(left="rsi_{rsi_len}", operator="gt", right="min_rsi"),
            ),
            name="hybrid_filter",
        ),
        stop_rule=ExitRule(rule_type="atr_multiple", params={"atr_feature": "atr_{atr_len}", "multiplier_param": "stop_atr_mult"}),
        take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr_param": "tp_rr"}),
        backtest_settings={"allow_short": False, "max_holding_bars": 72},
        description="Hybrid model mixing trend continuation and liquidity signals.",
        tags=("hybrid",),
    )
