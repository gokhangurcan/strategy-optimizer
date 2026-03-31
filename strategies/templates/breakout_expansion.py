"""Breakout expansion strategy template definition."""

from __future__ import annotations

from strategies.models import ExitRule, RuleCondition, RuleSet, StrategyTemplate


def build_template() -> StrategyTemplate:
    """Create breakout expansion template."""

    return StrategyTemplate(
        family="breakout_expansion",
        template_name="breakout_expansion_v1",
        components=("direction", "entry", "filters", "risk"),
        params={
            "donchian_len": [20, 55],
            "atr_len": [14, 21],
            "pivot_strength": [3, 5],
            "atr_break_threshold": [0.6, 0.8, 1.0, 1.2, 1.4],
            "min_bb_width": [0.002, 0.003, 0.005, 0.008, 0.012],
            "stop_atr_mult": [0.8, 1.0, 1.5, 2.0, 2.5],
            "tp_rr": [1.2, 1.5, 2.0, 2.5, 3.0, 4.0],
        },
        direction_rules=RuleSet(
            logic="any",
            conditions=(
                RuleCondition(left="structure_bias_close_ps{pivot_strength}", operator="eq", right=1.0),
                RuleCondition(left="structure_bias_close_ps{pivot_strength}", operator="eq", right=-1.0),
            ),
            name="direction_from_bias",
        ),
        entry_rules=RuleSet(
            logic="any",
            conditions=(
                RuleCondition(left="close", operator="gt", right="donchian_high_{donchian_len}"),
                RuleCondition(left="close", operator="lt", right="donchian_low_{donchian_len}"),
                RuleCondition(left="bos_bull_close_ps{pivot_strength}", operator="eq", right=1.0),
                RuleCondition(left="bos_bear_close_ps{pivot_strength}", operator="eq", right=1.0),
            ),
            name="breakout_entry",
        ),
        filter_rules=RuleSet(
            logic="all",
            conditions=(
                RuleCondition(left="atr_{atr_len}", operator="gt", right="atr_break_threshold"),
                RuleCondition(left="bb_width_20_2", operator="gt", right="min_bb_width"),
            ),
            name="expansion_filter",
        ),
        stop_rule=ExitRule(rule_type="atr_multiple", params={"atr_feature": "atr_{atr_len}", "multiplier_param": "stop_atr_mult"}),
        take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr_param": "tp_rr"}),
        backtest_settings={"allow_short": True, "max_holding_bars": 80},
        description="Volatility expansion breakout model.",
        tags=("breakout", "expansion"),
    )
