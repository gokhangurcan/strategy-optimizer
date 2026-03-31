"""Unit tests for modular indicator implementations."""

from __future__ import annotations

from datetime import datetime, timezone
import unittest

from app.pandas_compat import pd
from indicators import IndicatorParameterError, IndicatorRegistry, IndicatorService, IndicatorSpec


@unittest.skipUnless(hasattr(pd, "DataFrame"), "pandas is required for indicator tests.")
class IndicatorsLayerTest(unittest.TestCase):
    """Validate indicator registry, naming, parameters, and no-lookahead behavior."""

    def setUp(self) -> None:
        """Build deterministic OHLCV sample frame."""

        ts = pd.date_range("2026-01-01", periods=120, freq="h", tz="UTC")
        base = pd.Series(range(120), dtype="float64")
        self.frame = pd.DataFrame(
            {
                "timestamp": ts,
                "open": 100.0 + base * 0.1,
                "high": 101.0 + base * 0.1,
                "low": 99.0 + base * 0.1,
                "close": 100.5 + base * 0.1,
                "volume": 1000.0 + base * 5.0,
            }
        )
        self.registry = IndicatorRegistry()
        self.service = IndicatorService(self.registry)

    def test_registry_contains_all_expected_indicators(self) -> None:
        """Built-in registry should expose requested indicator set."""

        expected = {
            "ema",
            "sma",
            "wma",
            "rsi",
            "macd",
            "atr",
            "bollinger",
            "donchian",
            "stochastic",
            "cci",
        }
        self.assertTrue(expected.issubset(set(self.registry.list_names())))

    def test_ema_multi_parameter_columns(self) -> None:
        """EMA should produce deterministic columns per length."""

        asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
        out = self.registry.compute(
            spec=IndicatorSpec(name="ema", params={"lengths": [50, 20]}),
            frame=self.frame,
            asof_timestamp=asof,
        )
        self.assertEqual(list(out.columns), ["ema_20", "ema_50"])

    def test_macd_multi_parameter_columns(self) -> None:
        """MACD should produce line/signal/hist columns per parameter set."""

        asof = datetime(2026, 1, 4, 0, 0, tzinfo=timezone.utc)
        out = self.registry.compute(
            spec=IndicatorSpec(
                name="macd",
                params={"param_sets": [{"fast": 12, "slow": 26, "signal": 9}, {"fast": 8, "slow": 17, "signal": 5}]},
            ),
            frame=self.frame,
            asof_timestamp=asof,
        )
        self.assertIn("macd_line_8_17_5", out.columns)
        self.assertIn("macd_signal_12_26_9", out.columns)
        self.assertIn("macd_hist_12_26_9", out.columns)

    def test_no_lookahead_rows_after_asof_are_nan(self) -> None:
        """Indicator output after as-of timestamp should remain NaN."""

        asof = datetime(2026, 1, 2, 0, 0, tzinfo=timezone.utc)
        out = self.registry.compute(
            spec=IndicatorSpec(name="sma", params={"length": 5}),
            frame=self.frame,
            asof_timestamp=asof,
        )
        future_mask = self.frame["timestamp"] > asof
        self.assertTrue(out.loc[future_mask, "sma_5"].isna().all())

    def test_invalid_params_raise_meaningful_exception(self) -> None:
        """Invalid indicator parameters should raise IndicatorParameterError."""

        asof = datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc)
        with self.assertRaises(IndicatorParameterError):
            self.registry.compute(
                spec=IndicatorSpec(name="ema", params={"length": 0}),
                frame=self.frame,
                asof_timestamp=asof,
            )
        with self.assertRaises(IndicatorParameterError):
            self.registry.compute(
                spec=IndicatorSpec(name="macd", params={"fast": 26, "slow": 12}),
                frame=self.frame,
                asof_timestamp=asof,
            )

    def test_service_compute_many_mixed_specs(self) -> None:
        """IndicatorService should merge outputs from name and IndicatorSpec."""

        asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
        out = self.service.compute_many(
            names=[
                "atr",
                IndicatorSpec(name="rsi", params={"lengths": [14, 21]}),
                IndicatorSpec(name="bollinger", params={"length": 20, "std_mult": 2.0}),
            ],
            frame=self.frame,
            asof_timestamp=asof,
        )
        self.assertIn("atr_14", out.columns)
        self.assertIn("rsi_14", out.columns)
        self.assertIn("rsi_21", out.columns)
        self.assertIn("bb_mid_20_2", out.columns)
        self.assertIn("bb_upper_20_2", out.columns)


if __name__ == "__main__":
    unittest.main()
