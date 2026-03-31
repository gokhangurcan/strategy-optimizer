"""Unit tests for unified feature layer."""

from __future__ import annotations

from datetime import datetime, timezone
import tempfile
import unittest
from pathlib import Path

from app.pandas_compat import pd
from features import FeatureBuildConfig, FeatureService
from features.feature_store import FeatureStore
from features.validators import FeatureValidationError
from indicators import IndicatorInputError, IndicatorRegistry, IndicatorService, IndicatorSpec
from price_action import PriceActionEventSpec, PriceActionRegistry, PriceActionService


@unittest.skipUnless(hasattr(pd, "DataFrame"), "pandas is required for feature layer tests.")
class FeatureLayerTest(unittest.TestCase):
    """Validate feature build, metadata, and store behavior."""

    def setUp(self) -> None:
        """Build deterministic OHLCV sample frame."""

        ts = pd.date_range("2026-01-01", periods=100, freq="h", tz="UTC")
        close = pd.Series([100.0 + (i * 0.2) for i in range(100)], dtype="float64")
        high = close + 1.0
        low = close - 1.0
        open_ = close.shift(1).fillna(close.iloc[0])
        volume = pd.Series([1000.0 + i for i in range(100)], dtype="float64")
        self.frame = pd.DataFrame(
            {
                "timestamp": ts,
                "open": open_.to_numpy(),
                "high": high.to_numpy(),
                "low": low.to_numpy(),
                "close": close.to_numpy(),
                "volume": volume.to_numpy(),
            }
        )
        indicator_service = IndicatorService(IndicatorRegistry())
        price_action_service = PriceActionService(PriceActionRegistry())
        self.feature_service = FeatureService(
            indicator_service=indicator_service,
            price_action_service=price_action_service,
        )

    def test_build_unified_feature_table_from_config(self) -> None:
        """Builder should merge base + indicators + price action outputs."""

        config = FeatureBuildConfig(
            indicator_specs=[
                IndicatorSpec(name="ema", params={"lengths": [10, 20]}),
                IndicatorSpec(name="rsi", params={"length": 14}),
            ],
            price_action_specs=[
                PriceActionEventSpec(name="swings", params={"pivot_strength": 3}),
                PriceActionEventSpec(name="fvg", params={"min_gap": 0.0, "min_gap_ratio": 0.0}),
            ],
            include_base_columns=True,
            symbol="BTCUSDT",
            timeframe="1h",
            tags=["unit-test"],
        )
        asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
        table = self.feature_service.build_from_config(
            frame=self.frame,
            config=config,
            asof_timestamp=asof,
            store_in_memory=True,
        )

        self.assertIn("open", table.frame.columns)
        self.assertIn("ema_10", table.frame.columns)
        self.assertIn("ema_20", table.frame.columns)
        self.assertIn("rsi_14", table.frame.columns)
        self.assertIn("swing_high_ps3", table.frame.columns)
        self.assertIn("fvg_bull_mg_0_mr_0", table.frame.columns)
        self.assertIsNotNone(table.metadata)
        self.assertEqual(table.metadata.symbol, "BTCUSDT")  # type: ignore[union-attr]

    def test_missing_required_base_column_raises(self) -> None:
        """Missing OHLCV columns should fail schema validation."""

        bad_frame = self.frame.drop(columns=["volume"])
        config = FeatureBuildConfig(
            indicator_specs=[IndicatorSpec(name="ema", params={"length": 20})],
            price_action_specs=[],
        )
        asof = datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc)
        with self.assertRaises(FeatureValidationError):
            self.feature_service.build_from_config(
                frame=bad_frame,
                config=config,
                asof_timestamp=asof,
            )

    def test_duplicate_indicator_columns_raise(self) -> None:
        """Duplicate indicator specs should fail on duplicate columns."""

        config = FeatureBuildConfig(
            indicator_specs=[
                IndicatorSpec(name="ema", params={"length": 20}),
                IndicatorSpec(name="ema", params={"length": 20}),
            ],
            price_action_specs=[],
        )
        asof = datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc)
        with self.assertRaises(IndicatorInputError):
            self.feature_service.build_from_config(
                frame=self.frame,
                config=config,
                asof_timestamp=asof,
            )

    def test_feature_store_persist_csv_and_load(self) -> None:
        """Feature store should persist CSV + metadata and reload in memory."""

        config = FeatureBuildConfig(
            indicator_specs=[IndicatorSpec(name="ema", params={"length": 10})],
            price_action_specs=[PriceActionEventSpec(name="swings", params={"pivot_strength": 3})],
            symbol="BTCUSDT",
            timeframe="1h",
        )
        asof = datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc)
        table = self.feature_service.build_from_config(
            frame=self.frame,
            config=config,
            asof_timestamp=asof,
            store_in_memory=False,
        )

        store = FeatureStore()
        key = store.put(table)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "features.csv"
            persisted = store.persist(key=key, path=target, file_format="csv", include_metadata=True)
            self.assertTrue(persisted.exists())
            loaded_key = store.load(path=persisted, file_format="csv")
            loaded = store.get(loaded_key)
            self.assertIn("ema_10", loaded.frame.columns)
            self.assertIsNotNone(loaded.metadata)

    def test_feature_build_telemetry_reports_counts(self) -> None:
        """Telemetry should expose indicator/event counts and source metadata."""

        config = FeatureBuildConfig(
            indicator_specs=[IndicatorSpec(name="ema", params={"length": 10})],
            price_action_specs=[PriceActionEventSpec(name="swings", params={"pivot_strength": 3})],
            symbol="BTCUSDT",
            timeframe="1h",
        )
        asof = datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc)
        result = self.feature_service.build_from_config_with_telemetry(
            frame=self.frame,
            config=config,
            asof_timestamp=asof,
            cache_key="feat_test_key",
            cache_hit=False,
            cache_miss=True,
            cache_load_ms=1.0,
        )

        self.assertIn("ema_10", result.table.frame.columns)
        self.assertEqual(result.telemetry.source, "build")
        self.assertEqual(result.telemetry.cache_key, "feat_test_key")
        self.assertEqual(result.telemetry.indicator_column_count, len(result.table.feature_columns))
        self.assertEqual(result.telemetry.event_column_count, len(result.table.event_columns))
        self.assertGreater(result.telemetry.feature_rows, 0)
        self.assertTrue("ema_10" in result.telemetry.indicator_non_null_counts)


if __name__ == "__main__":
    unittest.main()
