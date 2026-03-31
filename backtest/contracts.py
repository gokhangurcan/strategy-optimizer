"""Backtest interface contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from backtest.models import BacktestResult
from data.models import DataSlice
from features.models import FeatureTable
from strategies.models import CandidateStrategy


class BacktestRunner(Protocol):
    """Runs backtests for one candidate strategy."""

    def run(
        self,
        strategy: CandidateStrategy,
        feature_table: FeatureTable,
        data_slice: DataSlice,
        asof_timestamp: datetime,
    ) -> BacktestResult:
        """Return a backtest result for a fixed slice and as-of timestamp."""

