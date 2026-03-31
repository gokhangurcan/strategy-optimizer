"""Pytest coverage for unified feature layer."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import unittest

try:
    import pytest
except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent.
    raise unittest.SkipTest("pytest is required for tests/test_feature_builder.py") from exc

from app.pandas_compat import pd
from features import FeatureBuildConfig, FeatureService
from features.feature_store import FeatureStore
from features.validators import FeatureValidationError
from indicators import IndicatorInputError, IndicatorRegistry, IndicatorService, IndicatorSpec
from price_action import PriceActionEventSpec, PriceActionRegistry, PriceActionService

pytestmark = pytest.mark.skipif(
    not hasattr(pd, "DataFrame"),
    reason="pandas is required for feature layer tests.",
)


@pytest.fixture
def feature_frame() -> pd.DataFrame:
    """Build deterministic OHLCV sample frame."""

    ts = pd.date_range("2026-01-01", periods=100, freq="h", tz="UTC")
    close = pd.Series([100.0 + (i * 0.2) for i in range(100)], dtype="float64")
    high = close + 1.0
    low = close - 1.0
    open_ = close.shift(1).fillna(close.iloc[0])
    volume = pd.Series([1000.0 + i for i in range(100)], dtype="float64")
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
def feature_service() -> FeatureService:
    """Create feature service with default registries."""

    indicator_service = IndicatorService(IndicatorRegistry())
    price_action_service = PriceActionService(PriceActionRegistry())
    return FeatureService(indicator_service=indicator_service, price_action_service=price_action_service)


def test_build_unified_feature_table_from_config(
    feature_service: FeatureService,
    feature_frame: pd.DataFrame,
) -> None:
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
    table = feature_service.build_from_config(
        frame=feature_frame,
        config=config,
        asof_timestamp=asof,
        store_in_memory=True,
    )

    assert "open" in table.frame.columns
    assert "ema_10" in table.frame.columns
    assert "ema_20" in table.frame.columns
    assert "rsi_14" in table.frame.columns
    assert "swing_high_ps3" in table.frame.columns
    assert "fvg_bull_mg_0_mr_0" in table.frame.columns
    assert table.metadata is not None
    assert table.metadata.symbol == "BTCUSDT"


def test_missing_required_base_column_raises(feature_service: FeatureService, feature_frame: pd.DataFrame) -> None:
    """Missing OHLCV columns should fail schema validation."""

    bad_frame = feature_frame.drop(columns=["volume"])
    config = FeatureBuildConfig(
        indicator_specs=[IndicatorSpec(name="ema", params={"length": 20})],
        price_action_specs=[],
    )
    asof = datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(FeatureValidationError):
        feature_service.build_from_config(frame=bad_frame, config=config, asof_timestamp=asof)


def test_duplicate_indicator_columns_raise(feature_service: FeatureService, feature_frame: pd.DataFrame) -> None:
    """Duplicate indicator specs should fail on duplicate columns."""

    config = FeatureBuildConfig(
        indicator_specs=[
            IndicatorSpec(name="ema", params={"length": 20}),
            IndicatorSpec(name="ema", params={"length": 20}),
        ],
        price_action_specs=[],
    )
    asof = datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(IndicatorInputError):
        feature_service.build_from_config(frame=feature_frame, config=config, asof_timestamp=asof)


def test_feature_build_is_deterministic(feature_service: FeatureService, feature_frame: pd.DataFrame) -> None:
    """Same config + same asof should produce identical feature table."""

    config = FeatureBuildConfig(
        indicator_specs=[IndicatorSpec(name="ema", params={"length": 10})],
        price_action_specs=[PriceActionEventSpec(name="swings", params={"pivot_strength": 3})],
        symbol="BTCUSDT",
        timeframe="1h",
    )
    asof = datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc)
    first = feature_service.build_from_config(frame=feature_frame, config=config, asof_timestamp=asof, store_in_memory=False)
    second = feature_service.build_from_config(
        frame=feature_frame,
        config=config,
        asof_timestamp=asof,
        store_in_memory=False,
    )
    assert first.frame.equals(second.frame)
    assert first.metadata is not None and second.metadata is not None
    assert first.metadata.feature_set_id == second.metadata.feature_set_id


def test_feature_store_persist_csv_and_load(feature_service: FeatureService, feature_frame: pd.DataFrame, tmp_path: Path) -> None:
    """Feature store should persist CSV + metadata and reload in memory."""

    config = FeatureBuildConfig(
        indicator_specs=[IndicatorSpec(name="ema", params={"length": 10})],
        price_action_specs=[PriceActionEventSpec(name="swings", params={"pivot_strength": 3})],
        symbol="BTCUSDT",
        timeframe="1h",
    )
    asof = datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc)
    table = feature_service.build_from_config(
        frame=feature_frame,
        config=config,
        asof_timestamp=asof,
        store_in_memory=False,
    )

    store = FeatureStore()
    key = store.put(table)
    target = tmp_path / "features.csv"
    persisted = store.persist(key=key, path=target, file_format="csv", include_metadata=True)
    assert persisted.exists()
    loaded_key = store.load(path=persisted, file_format="csv")
    loaded = store.get(loaded_key)
    assert "ema_10" in loaded.frame.columns
    assert loaded.metadata is not None
