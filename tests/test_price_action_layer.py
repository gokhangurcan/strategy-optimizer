"""Unit tests for modular price action event layer."""

from __future__ import annotations

from datetime import datetime, timezone
import unittest

from app.pandas_compat import pd
from price_action import PriceActionEventSpec, PriceActionParameterError, PriceActionRegistry, PriceActionService


@unittest.skipUnless(hasattr(pd, "DataFrame"), "pandas is required for price action tests.")
class PriceActionLayerTest(unittest.TestCase):
    """Validate price action detectors, naming, and no-lookahead contracts."""

    def setUp(self) -> None:
        """Build deterministic OHLCV sample frame."""

        ts = pd.date_range("2026-01-01", periods=80, freq="h", tz="UTC")
        close = pd.Series(
            [100, 102, 101, 104, 103, 105, 102, 106, 104, 107] * 8,
            dtype="float64",
        )
        high = close + 1.0
        low = close - 1.0
        open_ = close.shift(1).fillna(close.iloc[0])
        volume = pd.Series([1000.0 + i for i in range(len(ts))], dtype="float64")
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
        self.registry = PriceActionRegistry()
        self.service = PriceActionService(self.registry)

    def test_registry_contains_expected_detectors(self) -> None:
        """Registry should include all requested detector families."""

        expected_core = {"swings", "structure", "liquidity", "fvg", "bias"}
        self.assertTrue(expected_core.issubset(set(self.registry.list_names())))

    def test_swings_detection_columns_and_no_lookahead(self) -> None:
        """Swing detector should output deterministic columns and NaN after asof."""

        asof = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
        out = self.registry.compute(
            spec=PriceActionEventSpec(name="swings", params={"pivot_strength": 3}),
            frame=self.frame,
            asof_timestamp=asof,
        )
        self.assertIn("swing_high_ps3", out.columns)
        self.assertIn("swing_low_ps3", out.columns)
        self.assertIn("swing_high_level_ps3", out.columns)
        future_mask = self.frame["timestamp"] > asof
        self.assertTrue(out.loc[future_mask, "swing_high_ps3"].isna().all())

    def test_structure_detection_with_break_modes(self) -> None:
        """Structure detector should output HH/HL/LH/LL + BOS/CHoCH columns."""

        asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
        out_close = self.registry.compute(
            spec=PriceActionEventSpec(name="structure", params={"pivot_strength": 3, "break_mode": "close"}),
            frame=self.frame,
            asof_timestamp=asof,
        )
        self.assertIn("hh_ps3", out_close.columns)
        self.assertIn("ll_ps3", out_close.columns)
        self.assertIn("bos_bull_close_ps3", out_close.columns)
        self.assertIn("choch_bear_close_ps3", out_close.columns)

        out_wick = self.registry.compute(
            spec=PriceActionEventSpec(name="structure", params={"pivot_strength": 3, "break_mode": "wick"}),
            frame=self.frame,
            asof_timestamp=asof,
        )
        self.assertIn("bos_bull_wick_ps3", out_wick.columns)

    def test_liquidity_sweep_columns(self) -> None:
        """Liquidity detector should produce sweep and level columns."""

        asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
        out = self.registry.compute(
            spec=PriceActionEventSpec(
                name="liquidity",
                params={"pivot_sensitivity": 3, "tolerance": 0.001},
            ),
            frame=self.frame,
            asof_timestamp=asof,
        )
        self.assertIn("liq_sweep_high_ps3_tol_0p001", out.columns)
        self.assertIn("liq_sweep_low_ps3_tol_0p001", out.columns)

    def test_fvg_detection_columns(self) -> None:
        """FVG detector should output bullish and bearish gap columns."""

        asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
        out = self.registry.compute(
            spec=PriceActionEventSpec(name="fvg", params={"min_gap": 0.0, "min_gap_ratio": 0.0}),
            frame=self.frame,
            asof_timestamp=asof,
        )
        self.assertIn("fvg_bull_mg_0_mr_0", out.columns)
        self.assertIn("fvg_bear_mg_0_mr_0", out.columns)

    def test_structure_bias_output(self) -> None:
        """Bias detector should output state and change columns."""

        asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
        out = self.registry.compute(
            spec=PriceActionEventSpec(name="bias", params={"pivot_strength": 3, "break_mode": "close"}),
            frame=self.frame,
            asof_timestamp=asof,
        )
        self.assertIn("structure_bias_close_ps3", out.columns)
        self.assertIn("structure_bias_change_close_ps3", out.columns)
        non_na = out["structure_bias_close_ps3"].dropna()
        self.assertTrue(set(non_na.unique()).issubset({-1.0, 0.0, 1.0}))

    def test_invalid_params_raise_meaningful_exception(self) -> None:
        """Invalid parameters should raise PriceActionParameterError."""

        asof = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
        with self.assertRaises(PriceActionParameterError):
            self.registry.compute(
                spec=PriceActionEventSpec(name="swings", params={"pivot_strength": 0}),
                frame=self.frame,
                asof_timestamp=asof,
            )
        with self.assertRaises(PriceActionParameterError):
            self.registry.compute(
                spec=PriceActionEventSpec(name="structure", params={"break_mode": "invalid"}),
                frame=self.frame,
                asof_timestamp=asof,
            )

    def test_service_detect_many_with_specs(self) -> None:
        """PriceActionService should merge multiple detector outputs."""

        asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
        out = self.service.detect_many(
            names=[
                "swings",
                PriceActionEventSpec(name="structure", params={"pivot_strength": 3}),
                PriceActionEventSpec(name="fvg", params={"min_gap": 0.0}),
            ],
            frame=self.frame,
            asof_timestamp=asof,
        )
        self.assertIn("swing_high_ps3", out.columns)
        self.assertIn("hh_ps3", out.columns)
        self.assertIn("fvg_bull_mg_0_mr_0", out.columns)


if __name__ == "__main__":
    unittest.main()

