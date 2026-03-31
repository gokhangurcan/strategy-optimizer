"""Core data-layer models and report objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from app.pandas_compat import pd

SegmentType = Literal["simple", "rolling", "walkforward"]


@dataclass(slots=True, frozen=True)
class OHLCVBar:
    """Single OHLCV bar representation."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    symbol: str
    timeframe: str


@dataclass(slots=True)
class MissingBar:
    """Represents one missing timestamp detected in a continuous series."""

    timestamp: datetime


@dataclass(slots=True)
class CleaningReport:
    """Deterministic summary of data cleaning actions."""

    rows_before: int = 0
    rows_after: int = 0
    duplicates_removed: int = 0
    duplicate_timestamps_removed: int = 0
    sorted_by_timestamp: bool = True
    timezone: str | None = None
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ValidationReport:
    """Validation result with detailed issue tracking."""

    is_valid: bool
    required_columns_ok: bool
    null_counts: dict[str, int] = field(default_factory=dict)
    duplicate_timestamp_count: int = 0
    missing_bar_count: int = 0
    missing_bars: list[MissingBar] = field(default_factory=list)
    ohlc_sanity_ok: bool = True
    monotonic_timestamp_ok: bool = True
    issues: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SegmentMetadata:
    """Metadata attached to each data segment/window."""

    segment_type: SegmentType
    fold_id: str
    fold_index: int
    train_start_ts: datetime
    train_end_ts: datetime
    test_start_ts: datetime
    test_end_ts: datetime
    train_rows: int
    test_rows: int
    step_bars: int | None = None
    timeframe: str | None = None
    symbol: str | None = None
    notes: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DataSlice:
    """Train/test split container for one fold/window."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    start_ts: datetime
    end_ts: datetime
    fold_id: str
    metadata: SegmentMetadata | None = None

    def validate_temporal_order(self, timestamp_column: str = "timestamp") -> bool:
        """No-lookahead guard: train data must end before test data starts."""

        train_max = _extract_timestamp_bound(self.train_df, timestamp_column, bound="max")
        test_min = _extract_timestamp_bound(self.test_df, timestamp_column, bound="min")
        if train_max is None or test_min is None:
            return False
        return train_max < test_min


@dataclass(slots=True)
class DataPreparationResult:
    """Output bundle of data preparation stage."""

    cleaned_frame: pd.DataFrame
    cleaning_report: CleaningReport
    validation_report: ValidationReport
    dataset_summary: "DatasetSummary | None" = None
    dataset_signature: str = ""


@dataclass(slots=True)
class DatasetSummary:
    """Deterministic dataset summary emitted after clean/validate."""

    symbol: str
    timeframe: str
    row_count: int
    column_count: int
    start_ts: datetime | None
    end_ts: datetime | None
    timeframe_seconds: int | None
    missing_bar_count: int
    duplicate_rows_removed: int
    duplicate_timestamps_removed: int
    null_counts: dict[str, int] = field(default_factory=dict)
    timezone: str | None = None
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary for API/log payloads."""

        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "start_ts": None if self.start_ts is None else self.start_ts.isoformat(),
            "end_ts": None if self.end_ts is None else self.end_ts.isoformat(),
            "timeframe_seconds": self.timeframe_seconds,
            "missing_bar_count": self.missing_bar_count,
            "duplicate_rows_removed": self.duplicate_rows_removed,
            "duplicate_timestamps_removed": self.duplicate_timestamps_removed,
            "null_counts": dict(self.null_counts),
            "timezone": self.timezone,
            "issues": list(self.issues),
        }


@dataclass(slots=True)
class SegmentationSummary:
    """Compact deterministic summary for walk-forward segmentation."""

    segment_type: SegmentType
    fold_count: int
    fold_ids: list[str] = field(default_factory=list)
    total_train_rows: int = 0
    total_test_rows: int = 0
    train_start_ts: datetime | None = None
    train_end_ts: datetime | None = None
    test_start_ts: datetime | None = None
    test_end_ts: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize segmentation summary."""

        return {
            "segment_type": self.segment_type,
            "fold_count": self.fold_count,
            "fold_ids": list(self.fold_ids),
            "total_train_rows": self.total_train_rows,
            "total_test_rows": self.total_test_rows,
            "train_start_ts": None if self.train_start_ts is None else self.train_start_ts.isoformat(),
            "train_end_ts": None if self.train_end_ts is None else self.train_end_ts.isoformat(),
            "test_start_ts": None if self.test_start_ts is None else self.test_start_ts.isoformat(),
            "test_end_ts": None if self.test_end_ts is None else self.test_end_ts.isoformat(),
        }


@dataclass(slots=True)
class DataResearchBundle:
    """Research-ready data payload emitted by DataService."""

    prepared: DataPreparationResult
    slices: list[DataSlice]
    segmentation_summary: SegmentationSummary


def _extract_timestamp_bound(frame: Any, column: str, bound: Literal["min", "max"]) -> datetime | None:
    """Extract min/max timestamp from a frame column or index."""

    if frame is None:
        return None

    if hasattr(frame, "empty") and frame.empty:
        return None

    if hasattr(frame, "columns") and column in getattr(frame, "columns"):
        series = frame[column]
        value = series.max() if bound == "max" else series.min()
        return _as_datetime(value)

    if hasattr(frame, "index") and len(frame.index) > 0:
        index = frame.index
        value = index.max() if bound == "max" else index.min()
        return _as_datetime(value)

    return None


def _as_datetime(value: Any) -> datetime | None:
    """Convert pandas timestamp-like objects to native datetime."""

    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if hasattr(value, "to_pydatetime"):
        return value.to_pydatetime()
    return None
