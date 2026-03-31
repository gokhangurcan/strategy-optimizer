"""Validation checks for cleaned OHLCV frames."""

from __future__ import annotations

from dataclasses import dataclass

from app.constants import OHLCV_COLUMNS
from app.exceptions import DataLayerError
from app.pandas_compat import pd
from data.models import MissingBar, ValidationReport

_TIMEFRAME_TO_FREQ: dict[str, str] = {
    "1m": "1min",
    "3m": "3min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "2h": "2h",
    "4h": "4h",
    "6h": "6h",
    "8h": "8h",
    "12h": "12h",
    "1d": "1D",
    "1w": "1W",
}


@dataclass(slots=True)
class OHLCVDataValidator:
    """Validate cleaned OHLCV data and produce a structured report.

    Example:
        validator = OHLCVDataValidator()
        report = validator.validate(cleaned_frame, timeframe="1h")
    """

    timestamp_column: str = "timestamp"
    required_columns: tuple[str, ...] = OHLCV_COLUMNS
    max_missing_report: int = 500

    def validate(self, frame: pd.DataFrame, timeframe: str | None = None) -> ValidationReport:
        """Run required-column, null, monotonic, OHLC, and missing-bar checks."""

        if not hasattr(pd, "DataFrame"):
            raise DataLayerError("pandas is required by OHLCVDataValidator.")

        issues: list[str] = []
        required_columns_ok = True
        ohlc_sanity_ok = True
        monotonic_ok = True

        missing_cols = [column for column in self.required_columns if column not in frame.columns]
        if missing_cols:
            issues.append(f"missing_required_columns:{missing_cols}")
            required_columns_ok = False
            return ValidationReport(
                is_valid=False,
                required_columns_ok=False,
                issues=issues,
            )

        null_counts = {column: int(frame[column].isna().sum()) for column in self.required_columns}
        if any(value > 0 for value in null_counts.values()):
            issues.append("null_values_detected")

        duplicate_timestamp_count = int(frame.duplicated(subset=[self.timestamp_column]).sum())
        if duplicate_timestamp_count > 0:
            issues.append("duplicate_timestamps_detected")

        if not frame[self.timestamp_column].is_monotonic_increasing:
            monotonic_ok = False
            issues.append("timestamp_not_monotonic")

        ohlc_failures = self._ohlc_failures(frame)
        if ohlc_failures > 0:
            ohlc_sanity_ok = False
            issues.append(f"ohlc_sanity_failures:{ohlc_failures}")

        missing_bars = self._detect_missing_bars(frame, timeframe=timeframe)
        missing_bar_count = len(missing_bars)
        if missing_bar_count > 0:
            issues.append(f"missing_bars_detected:{missing_bar_count}")

        return ValidationReport(
            is_valid=len(issues) == 0,
            required_columns_ok=required_columns_ok,
            null_counts=null_counts,
            duplicate_timestamp_count=duplicate_timestamp_count,
            missing_bar_count=missing_bar_count,
            missing_bars=missing_bars,
            ohlc_sanity_ok=ohlc_sanity_ok,
            monotonic_timestamp_ok=monotonic_ok,
            issues=issues,
        )

    def _ohlc_failures(self, frame: pd.DataFrame) -> int:
        """Count rows that fail basic OHLC sanity constraints."""

        invalid_high_low = frame["high"] < frame["low"]
        invalid_open = (frame["open"] < frame["low"]) | (frame["open"] > frame["high"])
        invalid_close = (frame["close"] < frame["low"]) | (frame["close"] > frame["high"])
        failures = invalid_high_low | invalid_open | invalid_close
        return int(failures.sum())

    def _detect_missing_bars(self, frame: pd.DataFrame, timeframe: str | None) -> list[MissingBar]:
        """Detect missing timestamps using timeframe-derived frequency."""

        if timeframe is None or len(frame) < 2:
            return []

        freq = _TIMEFRAME_TO_FREQ.get(timeframe.lower())
        if freq is None:
            return []

        timestamp_series = frame[self.timestamp_column]
        timezone = getattr(timestamp_series.dt, "tz", None)
        full_range = pd.date_range(
            start=timestamp_series.iloc[0],
            end=timestamp_series.iloc[-1],
            freq=freq,
            tz=timezone,
        )
        missing_index = full_range.difference(pd.DatetimeIndex(timestamp_series))
        sliced = missing_index[: self.max_missing_report]
        return [MissingBar(timestamp=item.to_pydatetime()) for item in sliced]

