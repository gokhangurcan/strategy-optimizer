"""Walk-forward interface contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from walkforward.models import WalkForwardFoldResult
from walkforward.runner import WalkForwardRunResult


class WalkForwardRunner(Protocol):
    """Runs full walk-forward research cycle."""

    def run(
        self,
        asof_timestamp: datetime,
        train_bars: int,
        test_bars: int,
        step_bars: int,
        folds: int,
    ) -> list[WalkForwardFoldResult]:
        """Return ordered fold results."""

    def run_with_report(
        self,
        *,
        asof_timestamp: datetime,
        train_bars: int,
        test_bars: int,
        step_bars: int,
        folds: int,
    ) -> WalkForwardRunResult:
        """Return fold results with OOS summary report."""
