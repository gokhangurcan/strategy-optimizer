"""Deterministic segmentation utilities for research/backtest workflows."""

from __future__ import annotations

from dataclasses import dataclass

from app.exceptions import DataLayerError
from app.pandas_compat import pd
from data.models import DataSlice, SegmentMetadata


@dataclass(slots=True)
class OHLCVDataSegmenter:
    """Build simple, rolling, and walk-forward data windows.

    Example:
        segmenter = OHLCVDataSegmenter()
        folds = segmenter.split_walkforward(frame, train_bars=2000, test_bars=500, step_bars=250, folds=5)
    """

    timestamp_column: str = "timestamp"

    def split_train_test(
        self,
        frame: pd.DataFrame,
        *,
        train_ratio: float = 0.7,
        fold_id: str = "simple_000",
        symbol: str | None = None,
        timeframe: str | None = None,
    ) -> DataSlice:
        """Create one sequential train/test split by ratio."""

        if not (0.0 < train_ratio < 1.0):
            raise DataLayerError("train_ratio must be between 0 and 1.")
        self._ensure_frame(frame)
        split_idx = int(len(frame) * train_ratio)
        if split_idx <= 0 or split_idx >= len(frame):
            raise DataLayerError("train_ratio produced empty train or test split.")

        train_df = frame.iloc[:split_idx].copy()
        test_df = frame.iloc[split_idx:].copy()
        return self._build_slice(
            train_df=train_df,
            test_df=test_df,
            segment_type="simple",
            fold_index=0,
            fold_id=fold_id,
            step_bars=None,
            symbol=symbol,
            timeframe=timeframe,
        )

    def split_rolling(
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
        """Create rolling windows over sequential data."""

        self._ensure_frame(frame)
        self._ensure_window_sizes(train_bars, test_bars)
        step = step_bars if step_bars is not None else test_bars
        if step <= 0:
            raise DataLayerError("step_bars must be positive.")

        slices: list[DataSlice] = []
        start = 0
        fold_index = 0
        total = len(frame)

        while start + train_bars + test_bars <= total:
            train_end = start + train_bars
            test_end = train_end + test_bars
            train_df = frame.iloc[start:train_end].copy()
            test_df = frame.iloc[train_end:test_end].copy()
            fold_id = f"rolling_{fold_index:03d}"
            slices.append(
                self._build_slice(
                    train_df=train_df,
                    test_df=test_df,
                    segment_type="rolling",
                    fold_index=fold_index,
                    fold_id=fold_id,
                    step_bars=step,
                    symbol=symbol,
                    timeframe=timeframe,
                )
            )
            fold_index += 1
            if max_windows is not None and fold_index >= max_windows:
                break
            start += step

        return slices

    def split_walkforward(
        self,
        frame: pd.DataFrame,
        train_bars: int,
        test_bars: int,
        step_bars: int,
        folds: int,
    ) -> list[DataSlice]:
        """Create fixed-count walk-forward folds.

        Example:
            folds = segmenter.split_walkforward(frame, train_bars=2000, test_bars=500, step_bars=250, folds=5)
        """

        if folds <= 0:
            raise DataLayerError("folds must be positive.")
        rolling = self.split_rolling(
            frame=frame,
            train_bars=train_bars,
            test_bars=test_bars,
            step_bars=step_bars,
            max_windows=folds,
        )
        return [
            self._relabel_slice(item, segment_type="walkforward", fold_prefix="wf", fold_index=index)
            for index, item in enumerate(rolling)
        ]

    def _ensure_frame(self, frame: pd.DataFrame) -> None:
        """Validate input frame structure for segmentation."""

        if len(frame) == 0:
            raise DataLayerError("Cannot segment an empty frame.")
        if self.timestamp_column not in frame.columns:
            raise DataLayerError(f"Missing timestamp column: {self.timestamp_column!r}")
        if not frame[self.timestamp_column].is_monotonic_increasing:
            raise DataLayerError("Frame must be sorted by timestamp before segmentation.")

    def _ensure_window_sizes(self, train_bars: int, test_bars: int) -> None:
        """Validate window sizes."""

        if train_bars <= 0 or test_bars <= 0:
            raise DataLayerError("train_bars and test_bars must be positive.")

    def _build_slice(
        self,
        *,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        segment_type: str,
        fold_index: int,
        fold_id: str,
        step_bars: int | None,
        symbol: str | None,
        timeframe: str | None,
    ) -> DataSlice:
        """Build one DataSlice with attached metadata."""

        train_start = train_df[self.timestamp_column].iloc[0].to_pydatetime()
        train_end = train_df[self.timestamp_column].iloc[-1].to_pydatetime()
        test_start = test_df[self.timestamp_column].iloc[0].to_pydatetime()
        test_end = test_df[self.timestamp_column].iloc[-1].to_pydatetime()

        metadata = SegmentMetadata(
            segment_type=segment_type,  # type: ignore[arg-type]
            fold_id=fold_id,
            fold_index=fold_index,
            train_start_ts=train_start,
            train_end_ts=train_end,
            test_start_ts=test_start,
            test_end_ts=test_end,
            train_rows=len(train_df),
            test_rows=len(test_df),
            step_bars=step_bars,
            timeframe=timeframe,
            symbol=symbol,
        )
        return DataSlice(
            train_df=train_df,
            test_df=test_df,
            start_ts=train_start,
            end_ts=test_end,
            fold_id=fold_id,
            metadata=metadata,
        )

    def _relabel_slice(
        self,
        data_slice: DataSlice,
        *,
        segment_type: str,
        fold_prefix: str,
        fold_index: int,
    ) -> DataSlice:
        """Clone one slice with updated segment metadata."""

        fold_id = f"{fold_prefix}_{fold_index:03d}"
        metadata = data_slice.metadata
        if metadata is None:
            raise DataLayerError("Segment metadata is required for relabeling.")

        cloned_metadata = SegmentMetadata(
            segment_type=segment_type,  # type: ignore[arg-type]
            fold_id=fold_id,
            fold_index=fold_index,
            train_start_ts=metadata.train_start_ts,
            train_end_ts=metadata.train_end_ts,
            test_start_ts=metadata.test_start_ts,
            test_end_ts=metadata.test_end_ts,
            train_rows=metadata.train_rows,
            test_rows=metadata.test_rows,
            step_bars=metadata.step_bars,
            timeframe=metadata.timeframe,
            symbol=metadata.symbol,
            notes=dict(metadata.notes),
        )
        return DataSlice(
            train_df=data_slice.train_df,
            test_df=data_slice.test_df,
            start_ts=data_slice.start_ts,
            end_ts=data_slice.end_ts,
            fold_id=fold_id,
            metadata=cloned_metadata,
        )

