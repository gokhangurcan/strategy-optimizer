"""Pytest coverage for modular indicator implementations."""

from __future__ import annotations

from datetime import datetime, timezone
import unittest

try:
    import pytest
except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent.
    raise unittest.SkipTest("pytest is required for tests/test_indicators.py") from exc

from app.pandas_compat import pd
from indicators import (
    IndicatorInputError,
    IndicatorParameterError,
    IndicatorRegistry,
    IndicatorService,
    IndicatorSpec,
)

pytestmark = pytest.mark.skipif(
    not hasattr(pd, "DataFrame"),
    reason="pandas is required for indicator tests.",
)


@pytest.fixture
def indicator_frame() -> pd.DataFrame:
    """Build deterministic OHLCV sample frame."""

    ts = pd.date_range("2026-01-01", periods=120, freq="h", tz="UTC")
    base = pd.Series(range(120), dtype="float64")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": 100.0 + base * 0.1,
            "high": 101.0 + base * 0.1,
            "low": 99.0 + base * 0.1,
            "close": 100.5 + base * 0.1,
            "volume": 1000.0 + base * 5.0,
        }
    )


@pytest.fixture
def registry() -> IndicatorRegistry:
    """Return default indicator registry."""

    return IndicatorRegistry()


@pytest.fixture
def service(registry: IndicatorRegistry) -> IndicatorService:
    """Return indicator service wrapper."""

    return IndicatorService(registry)


def test_registry_contains_all_expected_indicators(registry: IndicatorRegistry) -> None:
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
    assert expected.issubset(set(registry.list_names()))


def test_ema_multi_parameter_columns(registry: IndicatorRegistry, indicator_frame: pd.DataFrame) -> None:
    """EMA should produce deterministic columns per length."""

    asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
    out = registry.compute(
        spec=IndicatorSpec(name="ema", params={"lengths": [50, 20]}),
        frame=indicator_frame,
        asof_timestamp=asof,
    )
    assert list(out.columns) == ["ema_20", "ema_50"]


def test_macd_multi_parameter_columns(registry: IndicatorRegistry, indicator_frame: pd.DataFrame) -> None:
    """MACD should produce line/signal/hist columns per parameter set."""

    asof = datetime(2026, 1, 4, 0, 0, tzinfo=timezone.utc)
    out = registry.compute(
        spec=IndicatorSpec(
            name="macd",
            params={"param_sets": [{"fast": 12, "slow": 26, "signal": 9}, {"fast": 8, "slow": 17, "signal": 5}]},
        ),
        frame=indicator_frame,
        asof_timestamp=asof,
    )
    assert "macd_line_8_17_5" in out.columns
    assert "macd_signal_12_26_9" in out.columns
    assert "macd_hist_12_26_9" in out.columns


def test_no_lookahead_rows_after_asof_are_nan(registry: IndicatorRegistry, indicator_frame: pd.DataFrame) -> None:
    """Indicator output after as-of timestamp should remain NaN."""

    asof = datetime(2026, 1, 2, 0, 0, tzinfo=timezone.utc)
    out = registry.compute(
        spec=IndicatorSpec(name="sma", params={"length": 5}),
        frame=indicator_frame,
        asof_timestamp=asof,
    )
    future_mask = indicator_frame["timestamp"] > asof
    assert out.loc[future_mask, "sma_5"].isna().all()


def test_indicator_determinism_same_input_same_output(
    registry: IndicatorRegistry,
    indicator_frame: pd.DataFrame,
) -> None:
    """Repeated compute calls should return identical output."""

    asof = datetime(2026, 1, 3, 6, 0, tzinfo=timezone.utc)
    spec = IndicatorSpec(name="rsi", params={"length": 14})
    first = registry.compute(spec=spec, frame=indicator_frame, asof_timestamp=asof)
    second = registry.compute(spec=spec, frame=indicator_frame, asof_timestamp=asof)
    assert first.equals(second)


def test_invalid_params_raise_meaningful_exception(registry: IndicatorRegistry, indicator_frame: pd.DataFrame) -> None:
    """Invalid indicator parameters should raise typed exceptions."""

    asof = datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(IndicatorParameterError):
        registry.compute(
            spec=IndicatorSpec(name="ema", params={"length": 0}),
            frame=indicator_frame,
            asof_timestamp=asof,
        )
    with pytest.raises(IndicatorParameterError):
        registry.compute(
            spec=IndicatorSpec(name="macd", params={"fast": 26, "slow": 12}),
            frame=indicator_frame,
            asof_timestamp=asof,
        )
    with pytest.raises(IndicatorInputError):
        registry.compute(
            spec=IndicatorSpec(name="unknown_indicator"),
            frame=indicator_frame,
            asof_timestamp=asof,
        )


def test_service_compute_many_mixed_specs(service: IndicatorService, indicator_frame: pd.DataFrame) -> None:
    """IndicatorService should merge outputs from name and IndicatorSpec."""

    asof = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
    out = service.compute_many(
        names=[
            "atr",
            IndicatorSpec(name="rsi", params={"lengths": [14, 21]}),
            IndicatorSpec(name="bollinger", params={"length": 20, "std_mult": 2.0}),
        ],
        frame=indicator_frame,
        asof_timestamp=asof,
    )
    assert "atr_14" in out.columns
    assert "rsi_14" in out.columns
    assert "rsi_21" in out.columns
    assert "bb_mid_20_2" in out.columns
    assert "bb_upper_20_2" in out.columns
