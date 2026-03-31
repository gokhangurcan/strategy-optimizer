"""Trend pullback strategy template definition."""

from __future__ import annotations

from strategies.models import ExitRule, RuleCondition, RuleSet, StrategyTemplate


def build_template() -> StrategyTemplate:
    """Create trend pullback template."""

    return StrategyTemplate(
        family="trend_pullback",
        template_name="trend_pullback_v1",
        components=("direction", "entry", "filters", "risk"),
        params={
            "ema_fast": [9, 12, 20],
            "ema_slow": [34, 50, 89],
            "rsi_len": [14, 21],
            "atr_len": [14, 21],
            "pivot_strength": [3, 5],
            "pullback_rsi_max": [40.0, 45.0, 50.0, 55.0, 60.0, 65.0],
            "stop_atr_mult": [0.8, 1.0, 1.5, 2.0, 2.5, 3.0],
            "tp_rr": [0.8, 1.0, 1.5, 2.0, 2.5, 3.0],
        },
        direction_rules=RuleSet(
            logic="all",
            conditions=(
                RuleCondition(left="ema_{ema_fast}", operator="gt", right="ema_{ema_slow}"),
                RuleCondition(left="structure_bias_close_ps{pivot_strength}", operator="gte", right=0.0),
            ),
            name="trend_filter",
        ),
        entry_rules=RuleSet(
            logic="all",
            conditions=(
                RuleCondition(left="rsi_{rsi_len}", operator="lt", right="pullback_rsi_max"),
                RuleCondition(left="close", operator="lt", right="ema_{ema_fast}"),
            ),
            name="pullback_entry",
        ),
        filter_rules=RuleSet(
            logic="all",
            conditions=(RuleCondition(left="atr_{atr_len}", operator="gt", right=0.0),),
            name="volatility_filter",
        ),
        stop_rule=ExitRule(rule_type="atr_multiple", params={"atr_feature": "atr_{atr_len}", "multiplier_param": "stop_atr_mult"}),
        take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr_param": "tp_rr"}),
        backtest_settings={"allow_short": False, "max_holding_bars": 96},
        description="Pullback entries in confirmed uptrends.",
        tags=("trend", "pullback"),
    )
