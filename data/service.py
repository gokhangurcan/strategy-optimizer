"""Data-layer service orchestration and preparation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from app.constants import DEFAULT_TIMEZONE
from app.pandas_compat import pd
from app.types import PathLike
from app.utils import fingerprint_payload
from data.contracts import DataCleaner, DataLoader, DataSegmenter, DataValidator
from data.data_cleaner import OHLCVDataCleaner
from data.data_loader import OHLCVDataLoader
from data.data_segmenter import OHLCVDataSegmenter
from data.data_validator import OHLCVDataValidator
from data.models import (
    DataPreparationResult,
    DataResearchBundle,
    DataSlice,
    DatasetSummary,
    SegmentationSummary,
    ValidationReport,
)

_TIMEFRAME_TO_SECONDS: dict[str, int] = {
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "6h": 21600,
    "8h": 28800,
    "12h": 43200,
    "1d": 86400,
    "1w": 604800,
}


@dataclass(slots=True)
class DataService:
    """Coordinates loading, cleaning, validation, and segmentation.

    Example:
        service = DataService.with_defaults(source_path="data/ohlcv.csv", source_type="csv")
        prepared = service.load_clean_validate(symbol="BTCUSDT", timeframe="1h")
        folds = service.build_walkforward_slices(prepared.cleaned_frame, 2000, 500, 250, 5)
    """

    loader: DataLoader | None = None
    cleaner: DataCleaner | None = None
    validator: DataValidator | None = None
    segmenter: DataSegmenter | None = None

    @classmethod
    def with_defaults(
        cls,
        *,
        source_path: PathLike,
        source_type: str = "csv",
        timestamp_column: str = "timestamp",
        timezone: str = DEFAULT_TIMEZONE,
    ) -> "DataService":
        """Create DataService with concrete pandas-based implementations."""

        return cls(
            loader=OHLCVDataLoader(
                source_path=source_path,
                source_type=source_type,
                timestamp_column=timestamp_column,
                timezone=timezone,
            ),
            cleaner=OHLCVDataCleaner(timestamp_column=timestamp_column, timezone=timezone),
            validator=OHLCVDataValidator(timestamp_column=timestamp_column),
            segmenter=OHLCVDataSegmenter(timestamp_column=timestamp_column),
        )

    def load_raw(
        self,
        symbol: str,
        timeframe: str,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        """Load raw OHLCV data from configured loader."""

        if self.loader is None:
            raise NotImplementedError("DataLoader implementation is not wired yet.")
        return self.loader.load(symbol=symbol, timeframe=timeframe, start=start, end=end)

    def clean_and_validate(
        self,
        frame: pd.DataFrame,
        timeframe: str | None = None,
        symbol: str | None = None,
    ) -> DataPreparationResult:
        """Run cleaner and validator sequentially and return reports.

        Example:
            result = service.clean_and_validate(frame, timeframe="1h")
            assert result.validation_report.is_valid
        """

        cleaning_report = None
        if self.cleaner is None:
            cleaned = frame.copy()
        elif isinstance(self.cleaner, OHLCVDataCleaner):
            cleaned, cleaning_report = self.cleaner.clean_with_report(frame)
        else:
            cleaned = self.cleaner.clean(frame)

        if cleaning_report is None:
            from data.models import CleaningReport

            cleaning_report = CleaningReport(
                rows_before=len(frame),
                rows_after=len(cleaned),
                notes=["external_cleaner_used"],
            )

        validation_report = self.validate(cleaned, timeframe=timeframe)
        dataset_summary = self._build_dataset_summary(
            frame=cleaned,
            symbol=symbol,
            timeframe=timeframe,
            cleaning_duplicates_removed=cleaning_report.duplicates_removed,
            cleaning_duplicate_timestamps_removed=cleaning_report.duplicate_timestamps_removed,
            validation_report=validation_report,
        )
        dataset_signature = self._build_dataset_signature(
            frame=cleaned,
            timeframe=timeframe,
            validation_report=validation_report,
        )
        return DataPreparationResult(
            cleaned_frame=cleaned,
            cleaning_report=cleaning_report,
            validation_report=validation_report,
            dataset_summary=dataset_summary,
            dataset_signature=dataset_signature,
        )

    def validate(self, frame: pd.DataFrame, timeframe: str | None = None) -> ValidationReport:
        """Validate cleaned frame and return structured report."""

        if self.validator is None:
            raise NotImplementedError("DataValidator implementation is not wired yet.")
        return self.validator.validate(frame, timeframe=timeframe)

    def load_clean_validate(
        self,
        symbol: str,
        timeframe: str,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> DataPreparationResult:
        """Load OHLCV data then run cleaner + validation."""

        raw = self.load_raw(symbol=symbol, timeframe=timeframe, start=start, end=end)
        return self.clean_and_validate(raw, timeframe=timeframe, symbol=symbol)

    def build_train_test_slice(
        self,
        frame: pd.DataFrame,
        *,
        train_ratio: float = 0.7,
        fold_id: str = "simple_000",
        symbol: str | None = None,
        timeframe: str | None = None,
    ) -> DataSlice:
        """Create one simple train/test split."""

        if self.segmenter is None:
            raise NotImplementedError("DataSegmenter implementation is not wired yet.")
        return self.segmenter.split_train_test(
            frame=frame,
            train_ratio=train_ratio,
            fold_id=fold_id,
            symbol=symbol,
            timeframe=timeframe,
        )

    def build_rolling_slices(
        self,
        frame: pd.DataFrame,
        *,
        train_bars: int,
        test_bars: int,
        step_bars: int | None = None,
        max_windows: int | None = None,
        symbol: str | None = None,
        timeframe: str | None = None,
    ) -> list[DataSlice]:
        """Create rolling train/test windows."""

        if self.segmenter is None:
            raise NotImplementedError("DataSegmenter implementation is not wired yet.")
        return self.segmenter.split_rolling(
            frame=frame,
            train_bars=train_bars,
            test_bars=test_bars,
            step_bars=step_bars,
            max_windows=max_windows,
            symbol=symbol,
            timeframe=timeframe,
        )

    def build_walkforward_slices(
        self,
        frame: pd.DataFrame,
        train_bars: int,
        test_bars: int,
        step_bars: int,
        folds: int,
    ) -> list[DataSlice]:
        """Create deterministic walk-forward folds."""

        if self.segmenter is None:
            raise NotImplementedError("DataSegmenter implementation is not wired yet.")
        return self.segmenter.split_walkforward(
            frame=frame,
            train_bars=train_bars,
            test_bars=test_bars,
            step_bars=step_bars,
            folds=folds,
        )

    def prepare_research_bundle(
        self,
        *,
        symbol: str,
        timeframe: str,
        asof_timestamp: datetime | None,
        train_bars: int,
        test_bars: int,
        step_bars: int,
        folds: int,
        start: datetime | None = None,
    ) -> DataResearchBundle:
        """Produce one research-ready bundle with dataset + segmentation telemetry."""

        prepared = self.load_clean_validate(
            symbol=symbol,
            timeframe=timeframe,
            start=start,
            end=asof_timestamp,
        )
        slices = self.build_walkforward_slices(
            prepared.cleaned_frame,
            train_bars=train_bars,
            test_bars=test_bars,
            step_bars=step_bars,
            folds=folds,
        )
        segmentation_summary = self._summarize_segmentation(slices=slices)
        return DataResearchBundle(
            prepared=prepared,
            slices=slices,
            segmentation_summary=segmentation_summary,
        )

    def _build_dataset_summary(
        self,
        *,
        frame: pd.DataFrame,
        symbol: str | None,
        timeframe: str | None,
        cleaning_duplicates_removed: int,
        cleaning_duplicate_timestamps_removed: int,
        validation_report: ValidationReport,
    ) -> DatasetSummary:
        """Build deterministic dataset summary for downstream telemetry."""

        start_ts = self._frame_bound(frame=frame, bound="start")
        end_ts = self._frame_bound(frame=frame, bound="end")
        normalized_timeframe = "" if timeframe is None else str(timeframe).strip()
        return DatasetSummary(
            symbol=(str(symbol) if symbol is not None else self._frame_symbol(frame)),
            timeframe=normalized_timeframe,
            row_count=int(len(frame)),
            column_count=int(len(frame.columns)),
            start_ts=start_ts,
            end_ts=end_ts,
            timeframe_seconds=_TIMEFRAME_TO_SECONDS.get(normalized_timeframe.lower()) if normalized_timeframe else None,
            missing_bar_count=int(validation_report.missing_bar_count),
            duplicate_rows_removed=int(cleaning_duplicates_removed),
            duplicate_timestamps_removed=int(cleaning_duplicate_timestamps_removed),
            null_counts=dict(validation_report.null_counts),
            timezone=self._frame_timezone(frame),
            issues=list(validation_report.issues),
        )

    def _build_dataset_signature(
        self,
        *,
        frame: pd.DataFrame,
        timeframe: str | None,
        validation_report: ValidationReport,
    ) -> str:
        """Build deterministic signature of cleaned dataset visible to pipeline."""

        start_ts = self._frame_bound(frame=frame, bound="start")
        end_ts = self._frame_bound(frame=frame, bound="end")
        close_sample: list[float] = []
        if "close" in frame.columns and len(frame) > 0:
            close_series = pd.to_numeric(frame["close"], errors="coerce").dropna()
            if len(close_series) > 0:
                step = max(1, int(len(close_series) / 32))
                close_sample = [round(float(item), 8) for item in close_series.iloc[::step].head(32).tolist()]
        payload = {
            "rows": int(len(frame)),
            "columns": [str(name) for name in frame.columns.tolist()],
            "start_ts": None if start_ts is None else start_ts.isoformat(),
            "end_ts": None if end_ts is None else end_ts.isoformat(),
            "timeframe": None if timeframe is None else str(timeframe),
            "missing_bar_count": int(validation_report.missing_bar_count),
            "duplicate_timestamp_count": int(validation_report.duplicate_timestamp_count),
            "close_sample": close_sample,
        }
        return fingerprint_payload(payload)

    def _summarize_segmentation(self, *, slices: list[DataSlice]) -> SegmentationSummary:
        """Build compact summary for walk-forward output windows."""

        if not slices:
            return SegmentationSummary(segment_type="walkforward", fold_count=0)

        fold_ids = [item.fold_id for item in slices]
        total_train_rows = int(sum(len(item.train_df) for item in slices))
        total_test_rows = int(sum(len(item.test_df) for item in slices))
        first = slices[0].metadata
        last = slices[-1].metadata
        segment_type = "walkforward"
        if first is not None:
            segment_type = first.segment_type
        return SegmentationSummary(
            segment_type=segment_type,  # type: ignore[arg-type]
            fold_count=len(slices),
            fold_ids=fold_ids,
            total_train_rows=total_train_rows,
            total_test_rows=total_test_rows,
            train_start_ts=None if first is None else first.train_start_ts,
            train_end_ts=None if last is None else last.train_end_ts,
            test_start_ts=None if first is None else first.test_start_ts,
            test_end_ts=None if last is None else last.test_end_ts,
        )

    def _frame_bound(self, *, frame: pd.DataFrame, bound: str) -> datetime | None:
        """Extract dataset boundary timestamp from cleaned frame."""

        if len(frame) == 0 or "timestamp" not in frame.columns:
            return None
        if bound == "start":
            value = frame["timestamp"].iloc[0]
        else:
            value = frame["timestamp"].iloc[-1]
        if isinstance(value, datetime):
            return value
        if hasattr(value, "to_pydatetime"):
            return value.to_pydatetime()
        return None

    def _frame_symbol(self, frame: pd.DataFrame) -> str:
        """Extract symbol from frame when column exists."""

        if "symbol" in frame.columns and len(frame) > 0:
            raw = frame["symbol"].iloc[-1]
            if raw is not None:
                return str(raw)
        return ""

    def _frame_timezone(self, frame: pd.DataFrame) -> str | None:
        """Extract timestamp timezone name when available."""

        if "timestamp" not in frame.columns or len(frame) == 0:
            return None
        series = pd.to_datetime(frame["timestamp"], errors="coerce", utc=False)
        tz = getattr(series.dt, "tz", None)
        if tz is None:
            return None
        return str(tz)
