"""Pytest coverage for concrete data-layer implementations."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import unittest

try:
    import pytest
except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent.
    raise unittest.SkipTest("pytest is required for tests/test_data_layer.py") from exc

from app.exceptions import DataLayerError
from app.pandas_compat import pd
from data.data_cleaner import OHLCVDataCleaner
from data.data_loader import OHLCVDataLoader
from data.data_segmenter import OHLCVDataSegmenter
from data.data_validator import OHLCVDataValidator
from data.service import DataService

pytestmark = pytest.mark.skipif(
    not hasattr(pd, "DataFrame"),
    reason="pandas is required for data-layer tests.",
)


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    """Synthetic OHLCV sample with one duplicate and one missing bar."""

    ts = pd.to_datetime(
        [
            "2026-01-01T00:00:00Z",
            "2026-01-01T01:00:00Z",
            "2026-01-01T03:00:00Z",
            "2026-01-01T03:00:00Z",
        ],
        utc=True,
    )
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": [100.0, 101.0, 102.0, 102.0],
            "high": [101.0, 102.0, 103.0, 103.0],
            "low": [99.0, 100.0, 101.0, 101.0],
            "close": [100.5, 101.5, 102.5, 102.5],
            "volume": [10.0, 11.0, 12.0, 12.0],
            "symbol": ["BTCUSDT", "BTCUSDT", "BTCUSDT", "BTCUSDT"],
            "timeframe": ["1h", "1h", "1h", "1h"],
        }
    )


def test_loader_reads_csv_and_applies_filters(tmp_path: Path, sample_frame: pd.DataFrame) -> None:
    """CSV loader should normalize timezone and apply date filter."""

    path = tmp_path / "ohlcv.csv"
    sample_frame.to_csv(path, index=False)

    loader = OHLCVDataLoader(source_path=path, source_type="csv")
    loaded = loader.load(
        symbol="BTCUSDT",
        timeframe="1h",
        start=datetime(2026, 1, 1, 1, 0, tzinfo=timezone.utc),
    )
    assert len(loaded) >= 2
    assert loaded["timestamp"].dt.tz is not None


def test_loader_supports_parquet_when_engine_available(tmp_path: Path, sample_frame: pd.DataFrame) -> None:
    """Parquet loader should work when a parquet engine is available."""

    path = tmp_path / "ohlcv.parquet"
    try:
        sample_frame.to_parquet(path, index=False)
    except Exception as exc:  # pragma: no cover - environment dependent.
        pytest.skip(f"Parquet engine unavailable: {exc}")

    loader = OHLCVDataLoader(source_path=path, source_type="parquet")
    loaded = loader.load(symbol="BTCUSDT", timeframe="1h")
    assert len(loaded) == len(sample_frame)


def test_cleaner_removes_duplicates_and_enforces_sort(sample_frame: pd.DataFrame) -> None:
    """Cleaner should drop duplicates and return sorted frame."""

    frame = sample_frame.iloc[::-1].reset_index(drop=True)
    cleaner = OHLCVDataCleaner()
    cleaned, report = cleaner.clean_with_report(frame)

    assert cleaned["timestamp"].is_monotonic_increasing
    assert report.duplicates_removed + report.duplicate_timestamps_removed > 0
    assert len(cleaned) < len(frame)


def test_validator_detects_missing_bars(sample_frame: pd.DataFrame) -> None:
    """Validator should report missing bars for known timeframe."""

    frame = sample_frame.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    validator = OHLCVDataValidator()
    report = validator.validate(frame, timeframe="1h")

    assert not report.is_valid
    assert report.missing_bar_count >= 1
    assert "missing_bars_detected:1" in report.issues


def test_validator_detects_ohlc_sanity_failures(sample_frame: pd.DataFrame) -> None:
    """Validator should flag invalid OHLC relationships."""

    frame = sample_frame.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").copy()
    frame.loc[frame.index[0], "high"] = frame.loc[frame.index[0], "low"] - 1.0

    report = OHLCVDataValidator().validate(frame, timeframe="1h")
    assert not report.ohlc_sanity_ok


def test_segmenter_builds_simple_rolling_and_walkforward() -> None:
    """Segmenter should create deterministic windows with metadata."""

    ts = pd.date_range("2026-01-01", periods=20, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [1.0] * 20,
            "high": [2.0] * 20,
            "low": [0.5] * 20,
            "close": [1.2] * 20,
            "volume": [10.0] * 20,
        }
    )
    segmenter = OHLCVDataSegmenter()

    simple = segmenter.split_train_test(frame, train_ratio=0.6, fold_id="simple_001")
    assert simple.validate_temporal_order()
    assert simple.metadata is not None
    assert simple.metadata.segment_type == "simple"

    rolling = segmenter.split_rolling(frame, train_bars=8, test_bars=4, step_bars=4)
    assert len(rolling) >= 2
    assert all(item.validate_temporal_order() for item in rolling)

    walkforward = segmenter.split_walkforward(frame, train_bars=8, test_bars=4, step_bars=4, folds=2)
    assert len(walkforward) == 2
    assert all(item.metadata is not None and item.metadata.segment_type == "walkforward" for item in walkforward)


def test_segmenter_invalid_ratio_raises(sample_frame: pd.DataFrame) -> None:
    """Edge-case guard: invalid train ratio should fail fast."""

    frame = sample_frame.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    with pytest.raises(DataLayerError):
        OHLCVDataSegmenter().split_train_test(frame, train_ratio=1.0)


def test_data_service_end_to_end_preparation(tmp_path: Path, sample_frame: pd.DataFrame) -> None:
    """DataService should load, clean, and validate in one call."""

    path = tmp_path / "ohlcv.csv"
    sample_frame.to_csv(path, index=False)
    service = DataService.with_defaults(source_path=path, source_type="csv")
    prepared = service.load_clean_validate(symbol="BTCUSDT", timeframe="1h")

    assert prepared.cleaned_frame is not None
    assert prepared.cleaning_report is not None
    assert prepared.validation_report is not None
    assert prepared.dataset_summary is not None
    assert prepared.dataset_signature


def test_data_service_prepare_research_bundle_includes_segmentation_summary(
    tmp_path: Path,
    sample_frame: pd.DataFrame,
) -> None:
    """High-level data bundle should expose deterministic segmentation telemetry."""

    path = tmp_path / "ohlcv.csv"
    sample_frame.to_csv(path, index=False)
    service = DataService.with_defaults(source_path=path, source_type="csv")
    bundle = service.prepare_research_bundle(
        symbol="BTCUSDT",
        timeframe="1h",
        asof_timestamp=datetime(2026, 1, 1, 3, 0, tzinfo=timezone.utc),
        train_bars=2,
        test_bars=1,
        step_bars=1,
        folds=1,
    )

    assert bundle.prepared.dataset_summary is not None
    assert bundle.prepared.dataset_summary.row_count >= 3
    assert bundle.prepared.dataset_signature
    assert bundle.segmentation_summary.fold_count == len(bundle.slices)
    assert bundle.segmentation_summary.segment_type == "walkforward"
