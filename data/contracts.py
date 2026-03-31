"""Data-layer interface contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from app.pandas_compat import pd
from data.models import DataResearchBundle, DataSlice, ValidationReport


class DataLoader(Protocol):
    """Loads OHLCV data from one data source."""

    def load(
        self,
        symbol: str,
        timeframe: str,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        """Return raw OHLCV data."""


class DataCleaner(Protocol):
    """Applies deterministic data cleaning routines."""

    def clean(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return cleaned OHLCV data."""


class DataValidator(Protocol):
    """Validates dataset integrity before downstream usage."""

    def validate(self, frame: pd.DataFrame, timeframe: str | None = None) -> ValidationReport:
        """Return structured validation report."""


class DataSegmenter(Protocol):
    """Builds train/test splits for walk-forward research."""

    def split_train_test(
        self,
        frame: pd.DataFrame,
        *,
        train_ratio: float = 0.7,
        fold_id: str = "simple_000",
        symbol: str | None = None,
        timeframe: str | None = None,
    ) -> DataSlice:
        """Return one simple train/test split."""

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
        """Return rolling windows."""

    def split_walkforward(
        self,
        frame: pd.DataFrame,
        train_bars: int,
        test_bars: int,
        step_bars: int,
        folds: int,
    ) -> list[DataSlice]:
        """Return ordered data slices."""


class DataPreparationOrchestrator(Protocol):
    """High-level data orchestration contract for research cycles."""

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
        """Return cleaned dataset + deterministic walk-forward bundle."""
