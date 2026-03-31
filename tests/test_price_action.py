"""Pytest coverage for modular price action event layer."""

from __future__ import annotations

from datetime import datetime, timezone
import unittest

try:
    import pytest
except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent.
    raise unittest.SkipTest("pytest is required for tests/test_price_action.py") from exc

from app.pandas_compat import pd
from price_action import PriceActionEventSpec, PriceActionParameterError, PriceActionRegistry, PriceActionService

pytestmark = pytest.mark.skipif(
    not hasattr(pd, "DataFrame"),
    reason="pandas is required for price action tests.",
)


@pytest.fixture
def price_action_frame() -> pd.DataFrame:
    """Build deterministic OHLCV sample frame."""

    ts = pd.date_range("2026-01-01", periods=80, freq="h", tz="UTC")
    close = pd.Series([100, 102, 101, 104, 103, 105, 102, 106, 104, 107] * 8, dtype="float64")
    high = close + 1.0
    low = close - 1.0
    open_ = close.shift(1).fillna(close.iloc[0])
    volume = pd.Series([1000.0 + i for i in range(len(ts))], dtype="float64")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": open_.to_numpy(),
            "high": high.to_numpy(),
            "low": low.to_numpy(),
            "close": close.to_numpy(),
            "volume": volume.to_numpy(),
        }
    )


@pytest.fixture
def registry() -> PriceActionRegistry:
    """Return default price action registry."""

    return PriceActionRegistry()


@pytest.fixture
def service(registry: PriceActionRegistry) -> PriceActionService:
    """Return price action service wrapper."""

    return PriceActionService(registry)


def test_registry_contains_expected_detectors(registry: PriceActionRegistry) -> None:
    """Registry should include all requested detector families."""

    expected_core = {"swings", "structure", "liquidity", "fvg", "bias"}
    assert expected_core.issubset(set(registry.list_names()))


def test_swings_detection_columns_and_no_lookahead(
    registry: PriceActionRegistry,
    price_action_frame: pd.DataFrame,
) -> None:
    """Swing detector should output deterministic columns and NaN after asof."""

    asof = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
    out = registry.compute(
        spec=PriceActionEventSpec(name="swings", params={"pivot_strength": 3}),
        frame=price_action_frame,
        asof_timestamp=asof,
    )
    assert "swing_high_ps3" in out.columns
    assert "swing_low_ps3" in out.columns
    assert "swing_high_level_ps3" in out.columns
    future_mask = price_action_frame["timestamp"] > asof
    assert out.loc[future_mask, "swing_high_ps3"].isna().all()


def test_structure_detection_with_break_modes(
    registry: PriceActionRegistry,
    price_action_frame: pd.DataFrame,
) -> None:
    """Structure detector should output HH/HL/LH/LL + BOS/CHoCH columns."""

    asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
    out_close = registry.compute(
        spec=PriceActionEventSpec(name="structure", params={"pivot_strength": 3, "break_mode": "close"}),
        frame=price_action_frame,
        asof_timestamp=asof,
    )
    assert "hh_ps3" in out_close.columns
    assert "ll_ps3" in out_close.columns
    assert "bos_bull_close_ps3" in out_close.columns
    assert "choch_bear_close_ps3" in out_close.columns

    out_wick = registry.compute(
        spec=PriceActionEventSpec(name="structure", params={"pivot_strength": 3, "break_mode": "wick"}),
        frame=price_action_frame,
        asof_timestamp=asof,
    )
    assert "bos_bull_wick_ps3" in out_wick.columns


def test_liquidity_sweep_columns(registry: PriceActionRegistry, price_action_frame: pd.DataFrame) -> None:
    """Liquidity detector should produce sweep and level columns."""

    asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
    out = registry.compute(
        spec=PriceActionEventSpec(
            name="liquidity",
            params={"pivot_sensitivity": 3, "tolerance": 0.001},
        ),
        frame=price_action_frame,
        asof_timestamp=asof,
    )
    assert "liq_sweep_high_ps3_tol_0p001" in out.columns
    assert "liq_sweep_low_ps3_tol_0p001" in out.columns


def test_fvg_detection_columns(registry: PriceActionRegistry, price_action_frame: pd.DataFrame) -> None:
    """FVG detector should output bullish and bearish gap columns."""

    asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
    out = registry.compute(
        spec=PriceActionEventSpec(name="fvg", params={"min_gap": 0.0, "min_gap_ratio": 0.0}),
        frame=price_action_frame,
        asof_timestamp=asof,
    )
    assert "fvg_bull_mg_0_mr_0" in out.columns
    assert "fvg_bear_mg_0_mr_0" in out.columns


def test_structure_bias_output(registry: PriceActionRegistry, price_action_frame: pd.DataFrame) -> None:
    """Bias detector should output state and change columns."""

    asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
    out = registry.compute(
        spec=PriceActionEventSpec(name="bias", params={"pivot_strength": 3, "break_mode": "close"}),
        frame=price_action_frame,
        asof_timestamp=asof,
    )
    assert "structure_bias_close_ps3" in out.columns
    assert "structure_bias_change_close_ps3" in out.columns
    non_na = out["structure_bias_close_ps3"].dropna()
    assert set(non_na.unique()).issubset({-1.0, 0.0, 1.0})


def test_determinism_same_spec_same_output(
    registry: PriceActionRegistry,
    price_action_frame: pd.DataFrame,
) -> None:
    """Repeated compute calls should return identical event frame."""

    asof = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
    spec = PriceActionEventSpec(name="swings", params={"pivot_strength": 3})
    first = registry.compute(spec=spec, frame=price_action_frame, asof_timestamp=asof)
    second = registry.compute(spec=spec, frame=price_action_frame, asof_timestamp=asof)
    assert first.equals(second)


def test_invalid_params_raise_meaningful_exception(
    registry: PriceActionRegistry,
    price_action_frame: pd.DataFrame,
) -> None:
    """Invalid parameters should raise PriceActionParameterError."""

    asof = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
    with pytest.raises(PriceActionParameterError):
        registry.compute(
            spec=PriceActionEventSpec(name="swings", params={"pivot_strength": 0}),
            frame=price_action_frame,
            asof_timestamp=asof,
        )
    with pytest.raises(PriceActionParameterError):
        registry.compute(
            spec=PriceActionEventSpec(name="structure", params={"break_mode": "invalid"}),
            frame=price_action_frame,
            asof_timestamp=asof,
        )


def test_service_detect_many_with_specs(service: PriceActionService, price_action_frame: pd.DataFrame) -> None:
    """PriceActionService should merge multiple detector outputs."""

    asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
    out = service.detect_many(
        names=[
            "swings",
            PriceActionEventSpec(name="structure", params={"pivot_strength": 3}),
            PriceActionEventSpec(name="fvg", params={"min_gap": 0.0}),
        ],
        frame=price_action_frame,
        asof_timestamp=asof,
    )
    assert "swing_high_ps3" in out.columns
    assert "hh_ps3" in out.columns
    assert "fvg_bull_mg_0_mr_0" in out.columns
