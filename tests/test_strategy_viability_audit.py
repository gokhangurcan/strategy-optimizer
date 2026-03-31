"""Correctness/viability tests for rule binding and leaderboard eligibility."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.pandas_compat import pd
from backtest.executor import evaluate_ruleset
from dashboard.models import StrategyTableRow
from dashboard.service import DashboardJobManager
from indicators.momentum.cci import CCIIndicator
from strategies.generator.combination_filtering import StrategyCombinationFilter
from strategies.models import CandidateStrategy, ExitRule, RuleCondition, RuleSet, StrategyConfig, StrategyTemplate
from strategies.viability import assess_strategy_viability


def _base_frame(rows: int = 32) -> pd.DataFrame:
    """Build deterministic feature frame for tests."""

    ts = pd.date_range("2026-01-01", periods=rows, freq="h", tz="UTC")
    close = pd.Series([100.0 + idx * 0.2 for idx in range(rows)], dtype="float64")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": 1000.0,
            "rsi_14": 50.0,
            "atr_14": 1.0,
            "bos_bull_close_ps3": 0.0,
            "structure_bias_close_ps3": 1.0,
        }
    )


def _config(
    *,
    entry_rules: RuleSet,
    direction_rules: RuleSet | None = None,
    filter_rules: RuleSet | None = None,
) -> StrategyConfig:
    """Create minimal strategy config for diagnostics."""

    return StrategyConfig(
        id="test_cfg",
        family="test",
        template_name="test_v1",
        components=("direction", "entry", "risk"),
        params={"pullback_rsi_max": 45.0, "atr_break_threshold": 0.8},
        direction_rules=direction_rules
        or RuleSet(logic="all", conditions=(RuleCondition(left="close", operator="gt", right=0.0),)),
        entry_rules=entry_rules,
        filter_rules=filter_rules or RuleSet(logic="all", conditions=tuple()),
        stop_rule=ExitRule(rule_type="atr_multiple", params={"atr_feature": "atr_14", "multiplier": 1.0}),
        take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr": 1.5}),
        backtest_settings={"allow_long": True, "allow_short": False},
    )


def test_rule_operand_can_resolve_strategy_param() -> None:
    """Rule evaluation should resolve string operand from strategy params."""

    frame = _base_frame(rows=4)
    frame.loc[0, "rsi_14"] = 40.0
    frame.loc[1, "rsi_14"] = 50.0
    ruleset = RuleSet(
        logic="all",
        conditions=(RuleCondition(left="rsi_14", operator="lt", right="pullback_rsi_max"),),
    )
    assert evaluate_ruleset(
        frame=frame,
        bar_index=0,
        ruleset=ruleset,
        strategy_params={"pullback_rsi_max": 45.0},
    )
    assert not evaluate_ruleset(
        frame=frame,
        bar_index=1,
        ruleset=ruleset,
        strategy_params={"pullback_rsi_max": 45.0},
    )


def test_rule_operand_placeholder_resolves_feature_column() -> None:
    """Rule evaluation should resolve `{param}` placeholders to feature columns."""

    frame = _base_frame(rows=4)
    frame["ema_12"] = [101.0, 101.0, 101.0, 101.0]
    frame["ema_34"] = [100.0, 100.0, 100.0, 100.0]
    ruleset = RuleSet(
        logic="all",
        conditions=(RuleCondition(left="ema_{ema_fast}", operator="gt", right="ema_{ema_slow}"),),
    )
    assert evaluate_ruleset(
        frame=frame,
        bar_index=0,
        ruleset=ruleset,
        strategy_params={"ema_fast": 12, "ema_slow": 34},
    )


def test_combination_filter_keeps_any_logic_bidirectional_direction() -> None:
    """`any`-logic bullish/bearish alternatives should not be flagged as conflict."""

    template = StrategyTemplate(
        family="breakout",
        template_name="breakout_test_v1",
        components=("direction", "entry", "risk"),
        direction_rules=RuleSet(
            logic="any",
            conditions=(
                RuleCondition(left="structure_bias_close_ps3", operator="eq", right=1.0),
                RuleCondition(left="structure_bias_close_ps3", operator="eq", right=-1.0),
            ),
        ),
        entry_rules=RuleSet(logic="all", conditions=(RuleCondition(left="atr_14", operator="gt", right=0.1),)),
        filter_rules=RuleSet(logic="all", conditions=tuple()),
        stop_rule=ExitRule(rule_type="fixed_pct", params={"pct": 0.01}),
        take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr": 1.0}),
        params={"atr_len": [14], "stop_atr_mult": [1.0], "tp_rr": [1.5]},
    )
    result = StrategyCombinationFilter().filter(template=template, combinations=[{"atr_len": 14, "stop_atr_mult": 1.0, "tp_rr": 1.5}])
    assert len(result.accepted) == 1
    assert len(result.rejected) == 0


def test_viability_reports_invalid_binding_reason() -> None:
    """Missing feature binding should produce `invalid_feature_binding` reason."""

    frame = _base_frame()
    cfg = _config(
        entry_rules=RuleSet(logic="all", conditions=(RuleCondition(left="missing_feature", operator="eq", right=1.0),)),
    )
    report = assess_strategy_viability(strategy_config=cfg, frame=frame)
    assert not report.is_viable
    assert "invalid_feature_binding" in report.reason_codes


def test_viability_reports_no_entry_signal_reason() -> None:
    """Valid bindings with impossible threshold should produce no-entry reason."""

    frame = _base_frame()
    cfg = _config(
        entry_rules=RuleSet(logic="all", conditions=(RuleCondition(left="close", operator="gt", right=999999.0),)),
    )
    report = assess_strategy_viability(strategy_config=cfg, frame=frame)
    assert not report.is_viable
    assert any(reason in report.reason_codes for reason in ("no_entry_signal", "overfiltered"))


def test_leaderboard_eligibility_rejects_zero_trade_and_nan_rows() -> None:
    """Leaderboard guard should reject zero-trade and non-finite rows."""

    manager = DashboardJobManager()
    zero_trade_row = StrategyTableRow(strategy_id="s0", total_trades=0, final_score=0.5)
    eligible, reason = manager._leaderboard_eligibility(
        row=zero_trade_row,
        min_leaderboard_trades=1,
        min_final_score=0.01,
    )
    assert not eligible
    assert reason == "zero_or_low_trades"

    nan_row = StrategyTableRow(strategy_id="s1", total_trades=5, final_score=0.2, net_profit=float("nan"))
    eligible, reason = manager._leaderboard_eligibility(
        row=nan_row,
        min_leaderboard_trades=1,
        min_final_score=0.01,
    )
    assert not eligible
    assert reason == "invalid_metrics"

    low_score_row = StrategyTableRow(
        strategy_id="s2",
        total_trades=20,
        passed_folds=1,
        final_score=0.0,
        net_profit=10.0,
        total_return=0.01,
        profit_factor=1.2,
        win_rate=0.5,
        max_drawdown=0.1,
        expectancy=0.05,
    )
    eligible, reason = manager._leaderboard_eligibility(
        row=low_score_row,
        min_leaderboard_trades=1,
        min_final_score=0.01,
    )
    assert not eligible
    assert reason == "low_final_score"


def test_cci_matches_reference_mean_abs_deviation_formula() -> None:
    """CCI implementation should match rolling mean-absolute-deviation reference."""

    indicator = CCIIndicator(default_length=5)
    frame = _base_frame(rows=18)
    asof = datetime(2026, 1, 1, 17, tzinfo=timezone.utc)
    out = indicator.compute(frame=frame, asof_timestamp=asof, length=5)

    tp = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    sma = tp.rolling(window=5, min_periods=5).mean()
    mad = tp.rolling(window=5, min_periods=5).apply(
        lambda values: float((pd.Series(values, dtype="float64") - float(pd.Series(values, dtype="float64").mean())).abs().mean()),
        raw=True,
    )
    reference = (tp - sma) / (0.015 * mad.replace(0.0, pd.NA))
    valid_mask = reference.notna()
    assert valid_mask.any()
    assert (out.loc[valid_mask, "cci_5"] - reference.loc[valid_mask]).abs().max() < 1e-9


def test_initial_population_seed_changes_with_generation() -> None:
    """Seed generation should include generation index to avoid deterministic repeats."""

    template = StrategyTemplate(
        family="test_family",
        template_name="test_template",
        components=("direction", "entry", "risk"),
        direction_rules=RuleSet(logic="all", conditions=(RuleCondition(left="close", operator="gt", right=0.0),)),
        entry_rules=RuleSet(logic="all", conditions=(RuleCondition(left="close", operator="gt", right=0.0),)),
        filter_rules=RuleSet(logic="all", conditions=tuple()),
        stop_rule=ExitRule(rule_type="fixed_pct", params={"pct": 0.01}),
        take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr": 1.5}),
        params={"x": [1, 2, 3]},
    )
    registry = type("Registry", (), {"list_templates": lambda self: ["test_template"], "get": lambda self, _: template})()

    class _StubGenerator:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def generate_with_stats(self, **kwargs: object) -> object:
            self.calls.append(int(kwargs["random_state"]))
            return SimpleNamespace(candidate_strategies=[])

    stub = _StubGenerator()
    pipeline = SimpleNamespace(strategy_generator=stub)
    runtime_config = SimpleNamespace(
        strategy_generation=SimpleNamespace(max_candidates=4, random_state=11, families=["test_family"])
    )

    manager = DashboardJobManager()
    manager._generate_initial_population(
        pipeline=pipeline,
        template_registry=registry,
        runtime_config=runtime_config,
        generation=0,
    )
    manager._generate_initial_population(
        pipeline=pipeline,
        template_registry=registry,
        runtime_config=runtime_config,
        generation=1,
    )
    assert stub.calls == [11, 9984]


def test_filter_tested_candidates_skips_known_fingerprints() -> None:
    """Already-tested fingerprints should be removed before next-cycle handoff."""

    manager = DashboardJobManager()
    cfg_a = _config(entry_rules=RuleSet(logic="all", conditions=(RuleCondition(left="close", operator="gt", right=100.0),)))
    cfg_b = _config(entry_rules=RuleSet(logic="all", conditions=(RuleCondition(left="close", operator="gt", right=200.0),)))
    cfg_a.id = "cfg_a"
    cfg_b.id = "cfg_b"
    candidate_a = CandidateStrategy(config=cfg_a, generation=0, lineage=["a"])
    candidate_b = CandidateStrategy(config=cfg_b, generation=0, lineage=["b"])

    fp_a = manager._stable_candidate_fingerprint(candidate_a)
    filtered, skipped = manager._filter_tested_candidates(
        candidates=[candidate_a, candidate_b],
        tested_fingerprints={fp_a},
    )
    assert skipped == 1
    assert len(filtered) == 1
    assert filtered[0].strategy_id == candidate_b.strategy_id


def test_fallback_mode_escalates_by_empty_streak() -> None:
    """Consecutive empty cycles should escalate fallback mode deterministically."""

    manager = DashboardJobManager()
    assert manager._fallback_mode_for_empty_streak(0) == "normal"
    assert manager._fallback_mode_for_empty_streak(1) == "boost_novelty"
    assert manager._fallback_mode_for_empty_streak(2) == "broad_exploration"
    assert manager._fallback_mode_for_empty_streak(3) == "fingerprint_audit"


def test_research_plan_prefers_fresh_exploration_on_broad_mode() -> None:
    """Broad fallback mode should shift mix toward fresh exploration."""

    manager = DashboardJobManager()
    runtime_config = SimpleNamespace(
        strategy_generation=SimpleNamespace(
            max_candidates=12,
            exploration_ratio=0.3,
            mutation_ratio=0.4,
            crossover_ratio=0.2,
            novelty_ratio=0.1,
        )
    )
    plan = manager._resolve_cycle_research_plan(
        runtime_config=runtime_config,
        fallback_mode="broad_exploration",
        empty_streak=2,
        current_population=[CandidateStrategy(config=_config(entry_rules=RuleSet(logic="all", conditions=(RuleCondition(left="close", operator="gt", right=10.0),))), generation=0, lineage=["x"])],
    )
    assert plan.fresh_target >= 4
    assert plan.exploration_passes >= 2


def test_semantic_row_pruning_removes_near_identical_rows() -> None:
    """Semantic pruning should drop near-identical rows from same template group."""

    manager = DashboardJobManager()
    base = StrategyTableRow(
        strategy_id="s0",
        family="hybrid",
        template_name="hybrid_v1",
        final_score=0.41,
        ranking_score=0.40,
        net_profit=120.0,
        total_return=0.12,
        profit_factor=1.40,
        win_rate=0.52,
        max_drawdown=0.10,
        total_trades=120,
    )
    similar = StrategyTableRow(
        strategy_id="s1",
        family="hybrid",
        template_name="hybrid_v1",
        final_score=0.409,
        ranking_score=0.401,
        net_profit=119.0,
        total_return=0.119,
        profit_factor=1.39,
        win_rate=0.521,
        max_drawdown=0.101,
        total_trades=121,
    )
    kept, removed = manager._apply_semantic_row_pruning(
        rows=[base, similar],
        semantic_signatures={"s0": "sig_a", "s1": "sig_a"},
        max_per_group=1,
        distance_threshold=0.02,
    )
    assert removed == 1
    assert len(kept) == 1


def test_leaderboard_group_caps_limit_template_overrepresentation() -> None:
    """Template/family caps should keep leaderboard composition diverse."""

    manager = DashboardJobManager()
    rows = [
        StrategyTableRow(strategy_id=f"h{i}", family="hybrid", template_name="hybrid_v1", final_score=0.5 - i * 0.01)
        for i in range(6)
    ]
    rows.extend(
        StrategyTableRow(strategy_id=f"m{i}", family="mean_reversion", template_name="mean_reversion_v1", final_score=0.3 - i * 0.01)
        for i in range(3)
    )
    kept, discards = manager._apply_leaderboard_group_caps(
        rows=rows,
        max_per_template=2,
        max_per_family=3,
    )
    assert len([row for row in kept if row.template_name == "hybrid_v1"]) == 2
    assert len([row for row in kept if row.family == "hybrid"]) <= 3
    assert discards["template_cap"] >= 1
