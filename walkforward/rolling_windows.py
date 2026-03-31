"""Rolling training/testing window models for walk-forward research."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from app.pandas_compat import pd
from data.models import DataSlice


@dataclass(slots=True)
class WalkForwardWindow:
    """One train/test window derived from a `DataSlice`."""

    fold_id: str
    fold_index: int
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    train_rows: int
    test_rows: int
    metadata: dict[str, object]


@dataclass(slots=True)
class RollingWindowManager:
    """Convert data slices into deterministic window objects."""

    timestamp_column: str = "timestamp"

    def build(self, data_slices: list[DataSlice]) -> list[WalkForwardWindow]:
        """Build ordered walk-forward windows from data slices."""

        windows: list[WalkForwardWindow] = []
        for index, item in enumerate(data_slices):
            if not item.validate_temporal_order(self.timestamp_column):
                raise ValueError(f"Leakage guard failed for fold: {item.fold_id}")

            train_start = self._bound(item.train_df, "min")
            train_end = self._bound(item.train_df, "max")
            test_start = self._bound(item.test_df, "min")
            test_end = self._bound(item.test_df, "max")
            if train_end is None or test_start is None or train_start is None or test_end is None:
                raise ValueError(f"Cannot infer timestamp bounds for fold: {item.fold_id}")

            if not (train_end < test_start):
                raise ValueError(f"Temporal overlap detected in fold: {item.fold_id}")

            meta = {
                "segment_type": None if item.metadata is None else item.metadata.segment_type,
                "step_bars": None if item.metadata is None else item.metadata.step_bars,
                "symbol": None if item.metadata is None else item.metadata.symbol,
                "timeframe": None if item.metadata is None else item.metadata.timeframe,
            }
            windows.append(
                WalkForwardWindow(
                    fold_id=item.fold_id,
                    fold_index=index if item.metadata is None else item.metadata.fold_index,
                    train_df=item.train_df,
                    test_df=item.test_df,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                    train_rows=len(item.train_df),
                    test_rows=len(item.test_df),
                    metadata=meta,
                )
            )

        windows.sort(key=lambda window: (window.fold_index, window.fold_id))
        return windows

    def _bound(self, frame: pd.DataFrame, kind: str) -> datetime | None:
        """Extract timestamp bound from frame."""

        if len(frame) == 0 or self.timestamp_column not in frame.columns:
            return None
        column = frame[self.timestamp_column]
        raw = column.min() if kind == "min" else column.max()
        if isinstance(raw, datetime):
            return raw
        if hasattr(raw, "to_pydatetime"):
            return raw.to_pydatetime()
        return None
