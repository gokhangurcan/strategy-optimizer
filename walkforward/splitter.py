"""Walk-forward split generation with data-segmenter compatibility."""

from __future__ import annotations

from dataclasses import dataclass

from app.pandas_compat import pd
from data.data_segmenter import OHLCVDataSegmenter
from data.models import DataSlice
from data.service import DataService


@dataclass(slots=True)
class WalkForwardSplitConfig:
    """Configuration for deterministic walk-forward split generation."""

    train_bars: int
    test_bars: int
    step_bars: int
    folds: int

    def validate(self) -> None:
        """Validate split parameters."""

        if self.train_bars <= 0:
            raise ValueError("WalkForwardSplitConfig.train_bars must be > 0.")
        if self.test_bars <= 0:
            raise ValueError("WalkForwardSplitConfig.test_bars must be > 0.")
        if self.step_bars <= 0:
            raise ValueError("WalkForwardSplitConfig.step_bars must be > 0.")
        if self.folds <= 0:
            raise ValueError("WalkForwardSplitConfig.folds must be > 0.")


@dataclass(slots=True)
class WalkForwardSplitter:
    """Produce walk-forward `DataSlice` folds from cleaned OHLCV frame.

    Example:
        splitter = WalkForwardSplitter()
        cfg = WalkForwardSplitConfig(train_bars=2000, test_bars=500, step_bars=250, folds=6)
        slices = splitter.split(frame=cleaned, config=cfg)
    """

    data_service: DataService | None = None
    segmenter: OHLCVDataSegmenter | None = None

    def split(self, *, frame: pd.DataFrame, config: WalkForwardSplitConfig) -> list[DataSlice]:
        """Return leakage-safe walk-forward slices."""

        config.validate()
        if self.data_service is not None:
            slices = self.data_service.build_walkforward_slices(
                frame=frame,
                train_bars=config.train_bars,
                test_bars=config.test_bars,
                step_bars=config.step_bars,
                folds=config.folds,
            )
        else:
            segmenter = self.segmenter or OHLCVDataSegmenter()
            slices = segmenter.split_walkforward(
                frame=frame,
                train_bars=config.train_bars,
                test_bars=config.test_bars,
                step_bars=config.step_bars,
                folds=config.folds,
            )

        for item in slices:
            if not item.validate_temporal_order():
                raise ValueError(f"Walk-forward split violates temporal order: {item.fold_id}")
        return slices
