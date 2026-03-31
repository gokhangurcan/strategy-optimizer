"""Mean reversion strategy template definition."""

from __future__ import annotations

from strategies.models import ExitRule, RuleCondition, RuleSet, StrategyTemplate


def build_template() -> StrategyTemplate:
    """Create mean reversion template."""

    return StrategyTemplate(
        family="mean_reversion",
        template_name="mean_reversion_v1",
        components=("direction", "entry", "filters", "risk"),
        params={
            "bb_len": [20, 30],
            "bb_std": [2.0, 2.5],
            "rsi_len": [14, 21],
            "atr_len": [14, 21],
            "rsi_oversold": [20.0, 25.0, 30.0, 35.0, 40.0],
            "stop_atr_mult": [0.8, 1.0, 1.5, 2.0, 2.5],
            "tp_midband_factor": [0.4, 0.5, 0.75, 1.0, 1.25],
            "max_bb_width": [0.02, 0.04, 0.06, 0.08, 0.10],
        },
        direction_rules=RuleSet(
            logic="all",
            conditions=(RuleCondition(left="close", operator="gt", right=0.0),),
            name="direction_gate",
        ),
        entry_rules=RuleSet(
            logic="all",
            conditions=(
                RuleCondition(left="close", operator="lt", right="bb_lower_{bb_len}_{bb_std}"),
                RuleCondition(left="rsi_{rsi_len}", operator="lt", right="rsi_oversold"),
            ),
            name="lower_band_reversion_entry",
        ),
        filter_rules=RuleSet(
            logic="all",
            conditions=(RuleCondition(left="bb_width_{bb_len}_{bb_std}", operator="lt", right="max_bb_width"),),
            name="range_vol_filter",
        ),
        stop_rule=ExitRule(rule_type="atr_multiple", params={"atr_feature": "atr_{atr_len}", "multiplier_param": "stop_atr_mult"}),
        take_profit_rule=ExitRule(rule_type="signal", params={"target_feature": "bb_mid_{bb_len}_{bb_std}", "factor_param": "tp_midband_factor"}),
        backtest_settings={"allow_short": False, "max_holding_bars": 48},
        description="Range-bound mean reversion around volatility bands.",
        tags=("mean_reversion", "range"),
    )
