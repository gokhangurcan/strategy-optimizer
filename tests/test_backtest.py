"""Pytest coverage for deterministic modular backtest engine."""

from __future__ import annotations

from datetime import datetime, timezone
import unittest

try:
    import pytest
except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent.
    raise unittest.SkipTest("pytest is required for tests/test_backtest.py") from exc

from app.pandas_compat import pd
from backtest.engine import BacktestEngine
from backtest.models import BacktestSettings
from data.models import DataSlice
from features.models import FeatureTable
from strategies.models import CandidateStrategy, ExitRule, RuleCondition, RuleSet, StrategyConfig

pytestmark = pytest.mark.skipif(
    not hasattr(pd, "DataFrame"),
    reason="pandas is required for backtest tests.",
)


@pytest.fixture
def backtest_frame() -> pd.DataFrame:
    """Create shared synthetic OHLCV+signal frame."""

    rows: list[dict[str, float | pd.Timestamp]] = []
    start = pd.Timestamp("2025-01-01T00:00:00Z")
    for i in range(24):
        ts = start + pd.Timedelta(hours=i)
        price = 100.0 + i * 0.25
        rows.append(
            {
                "timestamp": ts,
                "open": price,
                "high": price + 0.4,
                "low": price - 0.4,
                "close": price + 0.1,
                "volume": 1_000 + i,
                "long_signal": 1.0 if i in {2, 8, 14, 20} else 0.0,
                "long_exit": 1.0 if i in {5, 11, 17, 23} else 0.0,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def asof() -> datetime:
    """As-of timestamp used by all backtest runs."""

    return datetime.now(timezone.utc)


def _build_candidate(
    *,
    max_positions: int,
    session: str | None,
    disable_price_exits: bool = False,
) -> CandidateStrategy:
    """Build one simple long-only config used by tests."""

    stop_rule = ExitRule(rule_type="signal", params={}) if disable_price_exits else ExitRule(rule_type="fixed_pct", params={"pct": 0.01})
    take_profit_rule = ExitRule(rule_type="signal", params={}) if disable_price_exits else ExitRule(rule_type="risk_reward", params={"rr": 1.5})

    config = StrategyConfig(
        id="test_strategy",
        family="unit_test",
        template_name="unit_template",
        components=("direction", "entry", "risk"),
        params={},
        direction_rules=RuleSet(logic="all", conditions=(RuleCondition(left="close", operator="gt", right=0.0),)),
        entry_rules=RuleSet(logic="all", conditions=(RuleCondition(left="long_signal", operator="eq", right=1.0),)),
        filter_rules=RuleSet(logic="all", conditions=tuple()),
        stop_rule=stop_rule,
        take_profit_rule=take_profit_rule,
        backtest_settings={
            "allow_long": True,
            "allow_short": False,
            "max_positions": max_positions,
            "long_entry_column": "long_signal",
            "long_exit_column": "long_exit",
            "session": session,
        },
    )
    return CandidateStrategy(config=config)


def _build_inputs(*, frame: pd.DataFrame) -> tuple[FeatureTable, DataSlice]:
    """Build FeatureTable + DataSlice pair for test fold."""

    feature_table = FeatureTable(
        frame=frame,
        base_columns=["timestamp", "open", "high", "low", "close", "volume"],
        feature_columns=["long_signal"],
        event_columns=["long_exit"],
    )
    data_slice = DataSlice(
        train_df=frame.iloc[:8].copy(),
        test_df=frame.iloc[8:].copy(),
        start_ts=frame.iloc[8]["timestamp"].to_pydatetime(),
        end_ts=frame.iloc[-1]["timestamp"].to_pydatetime(),
        fold_id="fold_1",
    )
    return feature_table, data_slice


def test_repeat_runs_are_deterministic(backtest_frame: pd.DataFrame, asof: datetime) -> None:
    """Same input should produce identical trade outcomes."""

    engine = BacktestEngine(settings=BacktestSettings(initial_capital=10_000.0))
    candidate = _build_candidate(max_positions=1, session=None, disable_price_exits=True)
    feature_table, data_slice = _build_inputs(frame=backtest_frame.copy())

    result_a = engine.run(candidate, feature_table, data_slice, asof)
    result_b = engine.run(candidate, feature_table, data_slice, asof)

    assert result_a.summary == result_b.summary
    assert [(t.entry_px, t.exit_px, t.net_pnl) for t in result_a.trade_log] == [
        (t.entry_px, t.exit_px, t.net_pnl) for t in result_b.trade_log
    ]


def test_session_filter_blocks_entries(backtest_frame: pd.DataFrame, asof: datetime) -> None:
    """Signals outside configured session should not open trades."""

    engine = BacktestEngine(
        settings=BacktestSettings(
            initial_capital=10_000.0,
            session="09:00-10:00",
            session_timezone="UTC",
        )
    )
    candidate = _build_candidate(max_positions=1, session="09:00-10:00")
    feature_table, data_slice = _build_inputs(frame=backtest_frame.copy())

    result = engine.run(candidate, feature_table, data_slice, asof)
    assert len(result.trade_log) == 0


def test_max_position_limit_is_enforced(backtest_frame: pd.DataFrame, asof: datetime) -> None:
    """When entries keep firing and exits are disabled, only one position should open."""

    frame = backtest_frame.copy()
    frame["long_signal"] = 1.0
    frame["long_exit"] = 0.0
    feature_table, data_slice = _build_inputs(frame=frame)

    engine = BacktestEngine(settings=BacktestSettings(initial_capital=10_000.0, max_positions=1))
    candidate = _build_candidate(max_positions=1, session=None, disable_price_exits=True)

    result = engine.run(candidate, feature_table, data_slice, asof)
    assert len(result.trade_log) == 1
    assert len([fill for fill in result.fill_log if fill.action == "entry"]) == 1
