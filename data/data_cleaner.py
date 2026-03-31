"""Deterministic cleaning routines for OHLCV data."""

from __future__ import annotations

from dataclasses import dataclass

from app.constants import DEFAULT_TIMEZONE, OHLCV_COLUMNS
from app.exceptions import DataLayerError
from app.pandas_compat import pd
from data.models import CleaningReport


@dataclass(slots=True)
class OHLCVDataCleaner:
    """Clean OHLCV frames while preserving deterministic ordering.

    Example:
        cleaner = OHLCVDataCleaner()
        cleaned, report = cleaner.clean_with_report(raw_frame)
    """

    timestamp_column: str = "timestamp"
    timezone: str = DEFAULT_TIMEZONE
    required_columns: tuple[str, ...] = OHLCV_COLUMNS

    def clean(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return cleaned frame only (protocol-compatible helper)."""

        cleaned, _ = self.clean_with_report(frame)
        return cleaned

    def clean_with_report(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
        """Clean duplicates, enforce sort, and normalize timestamp timezone."""

        if not hasattr(pd, "DataFrame"):
            raise DataLayerError("pandas is required by OHLCVDataCleaner.")

        self._ensure_required_columns(frame)
        out = frame.copy()
        rows_before = len(out)

        out[self.timestamp_column] = self._normalize_timestamp(out[self.timestamp_column])

        before_drop = len(out)
        out = out.drop_duplicates(keep="last")
        duplicates_removed = before_drop - len(out)

        before_ts_drop = len(out)
        out = out.drop_duplicates(subset=[self.timestamp_column], keep="last")
        duplicate_timestamps_removed = before_ts_drop - len(out)

        out = out.sort_values(self.timestamp_column, kind="mergesort")
        out = out.reset_index(drop=True)

        for column in self.required_columns:
            if column != self.timestamp_column:
                out[column] = pd.to_numeric(out[column], errors="coerce")

        report = CleaningReport(
            rows_before=rows_before,
            rows_after=len(out),
            duplicates_removed=duplicates_removed,
            duplicate_timestamps_removed=duplicate_timestamps_removed,
            sorted_by_timestamp=True,
            timezone=self.timezone,
        )
        return out, report

    def _ensure_required_columns(self, frame: pd.DataFrame) -> None:
        """Raise if mandatory OHLCV columns are missing."""

        missing = [column for column in self.required_columns if column not in frame.columns]
        if missing:
            raise DataLayerError(f"Missing required OHLCV columns: {missing}")

    def _normalize_timestamp(self, series: pd.Series) -> pd.Series:
        """Parse timestamp and normalize to configured timezone."""

        parsed = pd.to_datetime(series, errors="raise")
        if getattr(parsed.dt, "tz", None) is None:
            return parsed.dt.tz_localize(self.timezone)
        return parsed.dt.tz_convert(self.timezone)

