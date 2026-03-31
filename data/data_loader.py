"""Deterministic OHLCV data loading for CSV and Parquet sources."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from app.constants import DEFAULT_TIMEZONE, OHLCV_COLUMNS
from app.exceptions import DataLayerError
from app.pandas_compat import pd
from app.types import PathLike
from app.utils import parse_datetime

_COLUMN_ALIASES: dict[str, str] = {
    "timestamp": "timestamp",
    "datetime": "timestamp",
    "date": "timestamp",
    "time": "timestamp",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    "vol": "volume",
    "tick_volume": "volume",
}


@dataclass(slots=True)
class OHLCVDataLoader:
    """Load OHLCV data from disk with deterministic filtering.

    Example:
        loader = OHLCVDataLoader(source_path="data/ohlcv.csv", source_type="csv")
        frame = loader.load(symbol="BTCUSDT", timeframe="1h")
    """

    source_path: PathLike
    source_type: str = "csv"
    timestamp_column: str = "timestamp"
    timezone: str = DEFAULT_TIMEZONE
    required_columns: tuple[str, ...] = OHLCV_COLUMNS
    read_kwargs: dict[str, Any] = field(default_factory=dict)

    def load(
        self,
        symbol: str,
        timeframe: str,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        """Load frame, enforce required columns, and apply time filters."""

        if not hasattr(pd, "DataFrame"):
            raise DataLayerError("pandas is required by OHLCVDataLoader.")

        frame = self._read_source()
        self._ensure_required_columns(frame)
        normalized = self._normalize_timestamp(frame)
        filtered = self._apply_time_filter(normalized, start=start, end=end)

        if "symbol" in filtered.columns:
            filtered = filtered[filtered["symbol"] == symbol]
        if "timeframe" in filtered.columns:
            filtered = filtered[filtered["timeframe"] == timeframe]

        return filtered.reset_index(drop=True)

    def _read_source(self) -> pd.DataFrame:
        """Read source file based on configured format."""

        path = Path(self.source_path)
        if not path.exists():
            raise DataLayerError(f"Data source not found: {path}")

        source_type = self.source_type.lower()
        if source_type == "csv":
            return self._read_csv_source(path)
        if source_type == "parquet":
            try:
                frame = pd.read_parquet(path, **self.read_kwargs)
                return self._rename_known_columns(frame)
            except Exception as exc:
                raise DataLayerError(
                    "Failed to read parquet file. Ensure a parquet engine (pyarrow/fastparquet) is installed."
                ) from exc
        raise DataLayerError(f"Unsupported source_type: {self.source_type!r}. Use 'csv' or 'parquet'.")

    def _read_csv_source(self, path: Path) -> pd.DataFrame:
        """Read CSV with support for headerless tabular OHLCV exports."""

        sample = self._peek_first_line(path)
        if self._looks_like_headerless_ohlcv(sample):
            return self._read_headerless_csv(path, sample=sample)

        frame = self._rename_known_columns(pd.read_csv(path, **self.read_kwargs))
        if self._has_required_columns(frame):
            return frame

        sniff_kwargs = dict(self.read_kwargs)
        sniff_kwargs.pop("sep", None)
        sniff_kwargs.pop("delimiter", None)
        sniff_kwargs["sep"] = None
        sniff_kwargs["engine"] = "python"
        sniffed = self._rename_known_columns(pd.read_csv(path, **sniff_kwargs))
        if self._has_required_columns(sniffed):
            return sniffed

        if self._looks_like_tabular_text(sample):
            return self._read_headerless_csv(path, sample=sample)
        return frame

    def _read_headerless_csv(self, path: Path, *, sample: str) -> pd.DataFrame:
        """Read headerless text export as OHLCV with deterministic column names."""

        delimiter = self._infer_delimiter(sample)
        read_kwargs = dict(self.read_kwargs)
        read_kwargs.pop("names", None)
        read_kwargs.pop("header", None)
        read_kwargs.pop("sep", None)
        read_kwargs.pop("delimiter", None)
        if delimiter is None:
            read_kwargs["sep"] = r"\s+"
            read_kwargs["engine"] = "python"
        else:
            read_kwargs["sep"] = delimiter
        return pd.read_csv(
            path,
            header=None,
            names=list(self.required_columns),
            **read_kwargs,
        )

    def _ensure_required_columns(self, frame: pd.DataFrame) -> None:
        """Raise if mandatory OHLCV columns are missing."""

        missing = [column for column in self.required_columns if column not in frame.columns]
        if missing:
            raise DataLayerError(f"Missing required OHLCV columns: {missing}")

    def _has_required_columns(self, frame: pd.DataFrame) -> bool:
        """Return true when all mandatory OHLCV columns are present."""

        return all(column in frame.columns for column in self.required_columns)

    def _rename_known_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Normalize common OHLCV header aliases to internal naming contract."""

        rename_map: dict[str, str] = {}
        for column in frame.columns:
            normalized = str(column).strip().lower()
            if normalized in _COLUMN_ALIASES:
                rename_map[column] = _COLUMN_ALIASES[normalized]
        if not rename_map:
            return frame
        return frame.rename(columns=rename_map)

    def _normalize_timestamp(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Parse and timezone-normalize timestamp column."""

        out = frame.copy()
        series = pd.to_datetime(out[self.timestamp_column], errors="raise")
        if getattr(series.dt, "tz", None) is None:
            series = series.dt.tz_localize(self.timezone)
        else:
            series = series.dt.tz_convert(self.timezone)
        out[self.timestamp_column] = series
        return out

    def _apply_time_filter(
        self,
        frame: pd.DataFrame,
        *,
        start: datetime | None,
        end: datetime | None,
    ) -> pd.DataFrame:
        """Filter frame between optional start/end timestamps."""

        out = frame
        if start is not None:
            start_ts = parse_datetime(start, default_tz=self.timezone)
            out = out[out[self.timestamp_column] >= start_ts]
        if end is not None:
            end_ts = parse_datetime(end, default_tz=self.timezone)
            out = out[out[self.timestamp_column] <= end_ts]
        return out

    def _peek_first_line(self, path: Path) -> str:
        """Read first non-empty line from source file."""

        with path.open("r", encoding="utf-8-sig", errors="ignore") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    return stripped
        return ""

    def _looks_like_headerless_ohlcv(self, sample: str) -> bool:
        """Heuristic for broker exports without a header row."""

        if not sample:
            return False
        if any(char.isalpha() for char in sample):
            return False
        delimiter = self._infer_delimiter(sample)
        if delimiter is None:
            return False
        parts = [item.strip() for item in sample.split(delimiter)]
        if len(parts) != len(self.required_columns):
            return False
        try:
            pd.to_datetime(parts[0], errors="raise")
            for item in parts[1:]:
                float(item)
        except Exception:
            return False
        return True

    def _looks_like_tabular_text(self, sample: str) -> bool:
        """Return true when line appears tabular and worth headerless fallback."""

        delimiter = self._infer_delimiter(sample)
        if delimiter is None:
            return False
        parts = [item.strip() for item in sample.split(delimiter)]
        return len(parts) == len(self.required_columns)

    def _infer_delimiter(self, sample: str) -> str | None:
        """Infer delimiter from the first line."""

        if "\t" in sample:
            return "\t"
        if "," in sample:
            return ","
        if ";" in sample:
            return ";"
        return None
