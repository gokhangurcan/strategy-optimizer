"""Trend continuation strategy template definition."""

from __future__ import annotations

from strategies.models import ExitRule, RuleCondition, RuleSet, StrategyTemplate


def build_template() -> StrategyTemplate:
    """Create trend continuation template."""

    return StrategyTemplate(
        family="trend_continuation",
        template_name="trend_continuation_v1",
        components=("direction", "entry", "filters", "risk"),
        params={
            "ema_fast": [9, 12, 20],
            "ema_slow": [21, 34, 50, 55, 89],
            "rsi_len": [14, 21],
            "rsi_entry_min": [44.0, 48.0, 52.0, 56.0, 60.0],
            "atr_len": [14, 21],
            "pivot_strength": [3, 5],
            "stop_atr_mult": [0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0],
            "tp_rr": [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0],
        },
        direction_rules=RuleSet(
            logic="all",
            conditions=(
                RuleCondition(left="ema_{ema_fast}", operator="gt", right="ema_{ema_slow}"),
                RuleCondition(left="structure_bias_close_ps{pivot_strength}", operator="eq", right=1.0),
            ),
            name="bull_trend_filter",
        ),
        entry_rules=RuleSet(
            logic="all",
            conditions=(
                RuleCondition(left="bos_bull_close_ps{pivot_strength}", operator="eq", right=1.0),
                RuleCondition(left="rsi_{rsi_len}", operator="gt", right="rsi_entry_min"),
            ),
            name="trend_continuation_entry",
        ),
        filter_rules=RuleSet(
            logic="all",
            conditions=(RuleCondition(left="atr_{atr_len}", operator="gt", right=0.0),),
            name="volatility_filter",
        ),
        stop_rule=ExitRule(rule_type="atr_multiple", params={"atr_feature": "atr_{atr_len}", "multiplier_param": "stop_atr_mult"}),
        take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr_param": "tp_rr"}),
        backtest_settings={"allow_short": False, "max_holding_bars": 120},
        description="Trend continuation with structure break confirmation.",
        tags=("trend", "continuation"),
    )
