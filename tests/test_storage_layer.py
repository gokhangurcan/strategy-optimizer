"""Unit tests for storage persistence and registry layer."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from app.pandas_compat import pd
from evaluation.models import EvaluationResult, MetricSet, QualityFilterResult, ScoreCard
from features.models import FeatureTable
from storage.db import SQLiteDB
from storage.feature_store_io import FeatureStoreIO
from storage.models import GenerationRecord
from storage.result_store import SQLiteResultStore
from storage.strategy_store import StrategyStore
from strategies.models import ExitRule, RuleCondition, RuleSet, StrategyConfig


def _build_strategy_config(strategy_id: str) -> StrategyConfig:
    """Create deterministic strategy config for persistence tests."""

    return StrategyConfig(
        id=strategy_id,
        family="test_family",
        template_name="test_template",
        components=("direction", "entry", "risk"),
        params={"ema_fast": 12, "ema_slow": 34},
        direction_rules=RuleSet(logic="all", conditions=(RuleCondition(left="close", operator="gt", right=0.0),)),
        entry_rules=RuleSet(logic="all", conditions=(RuleCondition(left="bos_bull_close_ps3", operator="eq", right=1.0),)),
        filter_rules=RuleSet(logic="all", conditions=tuple()),
        stop_rule=ExitRule(rule_type="fixed_pct", params={"pct": 0.01}),
        take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr": 2.0}),
    )


class StorageLayerTest(unittest.TestCase):
    """Validate strategy/result persistence and retrieval APIs."""

    def test_strategy_store_lookup_and_lineage(self) -> None:
        """Store strategy by id/hash and resolve parent-child relation."""

        with TemporaryDirectory() as temp_dir:
            db = SQLiteDB(Path(temp_dir) / "registry.sqlite")
            strategy_store = StrategyStore(db=db)

            parent_cfg = _build_strategy_config("parent_s")
            child_cfg = _build_strategy_config("child_s")

            parent = strategy_store.save_strategy_config(parent_cfg, generation=1)
            child = strategy_store.save_strategy_config(
                child_cfg,
                generation=2,
                parent_id=parent.strategy_id,
                lineage=[parent.strategy_id],
            )

            by_id = strategy_store.get_by_strategy_id(child.strategy_id)
            by_hash = strategy_store.get_by_hash(child.strategy_hash)
            children = strategy_store.list_children(parent.strategy_id)

            self.assertIsNotNone(by_id)
            self.assertIsNotNone(by_hash)
            self.assertEqual(by_id.strategy_id, child.strategy_id)  # type: ignore[union-attr]
            self.assertEqual(by_hash.strategy_id, child.strategy_id)  # type: ignore[union-attr]
            self.assertEqual([item.strategy_id for item in children], ["child_s"])

    def test_result_store_save_and_historical_performance(self) -> None:
        """Persist evaluation + generation rows and read historical performance."""

        with TemporaryDirectory() as temp_dir:
            db = SQLiteDB(Path(temp_dir) / "registry.sqlite")
            strategy_store = StrategyStore(db=db)
            result_store = SQLiteResultStore(db=db)

            cfg = _build_strategy_config("strategy_x")
            strategy_store.save_strategy_config(cfg, generation=3)

            evaluation = EvaluationResult(
                strategy_id="strategy_x",
                fold_id="fold_0",
                asof_timestamp=datetime.now(timezone.utc),
                metrics=MetricSet(
                    net_profit=250.0,
                    total_return=0.025,
                    profit_factor=1.45,
                    expectancy=0.12,
                    win_rate=0.54,
                    average_trade=8.3,
                    max_drawdown=0.08,
                    recovery_factor=0.3125,
                    total_trades=30,
                    sample_quality=0.71,
                ),
                quality_filter=QualityFilterResult(passed=True, reasons=[]),
                score_card=ScoreCard(
                    component_scores={"profitability": 0.62, "risk": 0.80, "consistency": 0.58, "robustness": 0.50, "sample_quality": 0.71},
                    weighted_contributions={},
                    pre_filter_score=0.64,
                    post_filter_score=0.64,
                    final_score=0.64,
                    passed_quality_filters=True,
                ),
                diagnostics={"note": "unit_test"},
            )
            stored_eval = result_store.save_evaluation_result(evaluation)
            stored_gen = result_store.save_generation_record(
                GenerationRecord(
                    generation=3,
                    strategy_id="strategy_x",
                    status="evaluated",
                    final_score=stored_eval.final_score,
                    passed_quality_filters=stored_eval.passed_quality_filters,
                    asof_timestamp=evaluation.asof_timestamp,
                )
            )

            latest = result_store.load_latest_evaluation("strategy_x")
            history = result_store.get_historical_performance("strategy_x")
            generation_rows = result_store.load_generation_history(strategy_id="strategy_x")

            self.assertIsNotNone(stored_eval.row_id)
            self.assertIsNotNone(stored_gen.row_id)
            self.assertIsNotNone(latest)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0].strategy_id, "strategy_x")
            self.assertEqual(len(generation_rows), 1)
            self.assertEqual(generation_rows[0].status, "evaluated")

    def test_feature_store_io_roundtrip_csv(self) -> None:
        """Persist and load feature table via CSV + JSON metadata."""

        with TemporaryDirectory() as temp_dir:
            store_io = FeatureStoreIO(root_dir=Path(temp_dir), default_format="csv")
            frame = pd.DataFrame(
                {
                    "timestamp": pd.date_range(start="2025-01-01", periods=6, freq="h", tz="UTC"),
                    "open": [1, 2, 3, 4, 5, 6],
                    "high": [2, 3, 4, 5, 6, 7],
                    "low": [0, 1, 2, 3, 4, 5],
                    "close": [1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
                    "volume": [100, 110, 120, 130, 140, 150],
                    "ema_12": [1.0, 1.3, 1.8, 2.5, 3.4, 4.2],
                    "bos_bull_close_ps3": [0, 0, 1, 0, 1, 0],
                }
            )
            table = FeatureTable(
                frame=frame,
                base_columns=["timestamp", "open", "high", "low", "close", "volume"],
                feature_columns=["ema_12"],
                event_columns=["bos_bull_close_ps3"],
            )

            artifact = store_io.save_feature_table(table, feature_set_id="feat_test", file_format="csv")
            loaded = store_io.load_feature_table(feature_set_id=artifact.feature_set_id)

            self.assertEqual(artifact.feature_set_id, "feat_test")
            self.assertEqual(list(loaded.frame.columns), list(frame.columns))
            self.assertEqual(loaded.base_columns, table.base_columns)
            self.assertEqual(loaded.feature_columns, table.feature_columns)
            self.assertEqual(loaded.event_columns, table.event_columns)


if __name__ == "__main__":
    unittest.main()
