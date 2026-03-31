"""Unit tests for deterministic modular backtest engine."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from app.pandas_compat import pd
from backtest.engine import BacktestEngine
from backtest.models import BacktestSettings
from data.models import DataSlice
from features.models import FeatureTable
from strategies.models import CandidateStrategy, ExitRule, RuleCondition, RuleSet, StrategyConfig


class BacktestEngineTest(unittest.TestCase):
    """Backtest engine integration tests on synthetic deterministic data."""

    def setUp(self) -> None:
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
        self.frame = pd.DataFrame(rows)
        self.asof = datetime.now(timezone.utc)

    def test_repeat_runs_are_deterministic(self) -> None:
        """Same input should produce identical trade outcomes."""

        engine = BacktestEngine(settings=BacktestSettings(initial_capital=10_000.0))
        candidate = self._build_candidate(max_positions=1, session=None, disable_price_exits=True)
        feature_table, data_slice = self._build_inputs()

        result_a = engine.run(candidate, feature_table, data_slice, self.asof)
        result_b = engine.run(candidate, feature_table, data_slice, self.asof)

        self.assertEqual(result_a.summary, result_b.summary)
        self.assertEqual([(t.entry_px, t.exit_px, t.net_pnl) for t in result_a.trade_log], [(t.entry_px, t.exit_px, t.net_pnl) for t in result_b.trade_log])

    def test_session_filter_blocks_entries(self) -> None:
        """Signals outside configured session should not open trades."""

        engine = BacktestEngine(
            settings=BacktestSettings(
                initial_capital=10_000.0,
                session="09:00-10:00",
                session_timezone="UTC",
            )
        )
        candidate = self._build_candidate(max_positions=1, session="09:00-10:00")
        feature_table, data_slice = self._build_inputs()

        result = engine.run(candidate, feature_table, data_slice, self.asof)
        self.assertEqual(len(result.trade_log), 0)

    def test_max_position_limit_is_enforced(self) -> None:
        """When entries keep firing and exits are disabled, only one position should open."""

        frame = self.frame.copy()
        frame["long_signal"] = 1.0
        frame["long_exit"] = 0.0
        feature_table, data_slice = self._build_inputs(frame=frame)

        engine = BacktestEngine(settings=BacktestSettings(initial_capital=10_000.0, max_positions=1))
        candidate = self._build_candidate(max_positions=1, session=None, disable_price_exits=True)

        result = engine.run(candidate, feature_table, data_slice, self.asof)
        self.assertEqual(len(result.trade_log), 1)
        self.assertEqual(len([fill for fill in result.fill_log if fill.action == "entry"]), 1)

    def _build_candidate(
        self,
        *,
        max_positions: int,
        session: str | None,
        disable_price_exits: bool = False,
    ) -> CandidateStrategy:
        """Build one simple long-only config used by tests."""

        stop_rule = ExitRule(rule_type="signal", params={}) if disable_price_exits else ExitRule(rule_type="fixed_pct", params={"pct": 0.01})
        take_profit_rule = (
            ExitRule(rule_type="signal", params={})
            if disable_price_exits
            else ExitRule(rule_type="risk_reward", params={"rr": 1.5})
        )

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

    def _build_inputs(
        self,
        *,
        frame: pd.DataFrame | None = None,
    ) -> tuple[FeatureTable, DataSlice]:
        """Build FeatureTable + DataSlice pair for test fold."""

        source = frame.copy() if frame is not None else self.frame.copy()
        feature_table = FeatureTable(
            frame=source,
            base_columns=["timestamp", "open", "high", "low", "close", "volume"],
            feature_columns=["long_signal"],
            event_columns=["long_exit"],
        )
        data_slice = DataSlice(
            train_df=source.iloc[:8].copy(),
            test_df=source.iloc[8:].copy(),
            start_ts=source.iloc[8]["timestamp"].to_pydatetime(),
            end_ts=source.iloc[-1]["timestamp"].to_pydatetime(),
            fold_id="fold_1",
        )
        return feature_table, data_slice


if __name__ == "__main__":
    unittest.main()
