"""Smoke tests for skeleton contracts and deterministic behavior."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib
import unittest

from app.pandas_compat import pd
from data.models import DataSlice, OHLCVBar
from strategies.generator import CandidateStrategyGenerator
from strategies.models import ExitRule, RuleCondition, RuleSet, StrategyTemplate


def _build_frame(start: datetime, count: int) -> object:
    """Build a tiny frame-like object using pandas when available."""

    if hasattr(pd, "date_range") and hasattr(pd, "DataFrame"):
        ts = pd.date_range(start=start, periods=count, freq="h", tz="UTC")
        return pd.DataFrame(
            {
                "timestamp": ts,
                "open": [1.0] * count,
                "high": [1.2] * count,
                "low": [0.8] * count,
                "close": [1.1] * count,
                "volume": [10.0] * count,
            }
        )
    return {"timestamp": [start + timedelta(hours=i) for i in range(count)]}


class ContractsSmokeTest(unittest.TestCase):
    """Basic import and contract checks for the skeleton."""

    def test_import_smoke(self) -> None:
        """All core packages should be importable."""

        packages = [
            "app",
            "data",
            "indicators",
            "price_action",
            "features",
            "strategies",
            "backtest",
            "evaluation",
            "evolution",
            "regime",
            "adaptation",
            "walkforward",
            "storage",
        ]
        for package in packages:
            importlib.import_module(package)

    def test_model_instantiation_smoke(self) -> None:
        """Core dataclasses should instantiate with expected fields."""

        bar = OHLCVBar(
            timestamp=datetime.now(timezone.utc),
            open=1.0,
            high=1.2,
            low=0.8,
            close=1.1,
            volume=10.0,
            symbol="BTCUSDT",
            timeframe="1h",
        )
        self.assertEqual(bar.symbol, "BTCUSDT")

    def test_generator_is_deterministic_for_same_seed(self) -> None:
        """Generator should produce stable candidate IDs for a fixed seed."""

        template = StrategyTemplate(
            family="trend_continuation",
            template_name="trend_template",
            components=("direction", "entry", "risk"),
            direction_rules=RuleSet(
                logic="all",
                conditions=(RuleCondition(left="ema_fast", operator="gt", right="ema_slow"),),
            ),
            entry_rules=RuleSet(
                logic="all",
                conditions=(RuleCondition(left="bos_bull_close_ps3", operator="eq", right=1.0),),
            ),
            stop_rule=ExitRule(rule_type="atr_multiple", params={"atr_feature": "atr_14", "multiplier_param": 1.5}),
            take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr_param": 2.0}),
            params={
                "ema_fast": [9, 12],
                "ema_slow": [21, 34],
            },
        )
        parameter_space = {
            "ema_fast": [9, 12],
            "ema_slow": [21, 34],
        }
        generator = CandidateStrategyGenerator()

        first = generator.generate(
            template=template,
            parameter_space=parameter_space,
            generation=1,
            max_candidates=3,
            random_state=7,
        )
        second = generator.generate(
            template=template,
            parameter_space=parameter_space,
            generation=1,
            max_candidates=3,
            random_state=7,
        )

        first_ids = [item.config.id for item in first]
        second_ids = [item.config.id for item in second]
        self.assertEqual(first_ids, second_ids)

    def test_data_slice_no_lookahead_contract(self) -> None:
        """Train/test split should maintain temporal order in contract check."""

        now = datetime.now(timezone.utc)
        train_df = _build_frame(start=now - timedelta(hours=10), count=5)
        test_df = _build_frame(start=now, count=5)
        data_slice = DataSlice(
            train_df=train_df,  # type: ignore[arg-type]
            test_df=test_df,  # type: ignore[arg-type]
            start_ts=now - timedelta(hours=10),
            end_ts=now + timedelta(hours=4),
            fold_id="fold_000",
        )
        self.assertTrue(data_slice.validate_temporal_order("timestamp"))


if __name__ == "__main__":
    unittest.main()
