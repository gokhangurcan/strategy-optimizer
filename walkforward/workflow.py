"""Walk-forward orchestration stubs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from app.pipeline import StrategyOptimizerPipeline
from data.service import DataService
from walkforward.models import WalkForwardFoldResult
from walkforward.runner import WalkForwardRunResult, WalkForwardRunner
from walkforward.splitter import WalkForwardSplitConfig, WalkForwardSplitter


@dataclass(slots=True)
class WalkForwardWorkflow:
    """Orchestrates repeated train-test slide cycles."""

    data_service: DataService
    pipeline: StrategyOptimizerPipeline
    runner: WalkForwardRunner | None = None
    last_run: WalkForwardRunResult | None = field(default=None, init=False)

    def run(
        self,
        asof_timestamp: datetime,
        train_bars: int,
        test_bars: int,
        step_bars: int,
        folds: int,
    ) -> list[WalkForwardFoldResult]:
        """Run walk-forward process with fixed window parameters."""

        run_result = self.run_with_report(
            asof_timestamp=asof_timestamp,
            train_bars=train_bars,
            test_bars=test_bars,
            step_bars=step_bars,
            folds=folds,
        )
        return run_result.fold_results

    def run_with_report(
        self,
        *,
        asof_timestamp: datetime,
        train_bars: int,
        test_bars: int,
        step_bars: int,
        folds: int,
    ) -> WalkForwardRunResult:
        """Run walk-forward and return fold-level results with summary report."""

        symbol = self.pipeline.config.data.symbol
        timeframe = self.pipeline.config.data.timeframe
        prepared = self.data_service.load_clean_validate(
            symbol=symbol,
            timeframe=timeframe,
        )
        frame = prepared.cleaned_frame

        split_config = WalkForwardSplitConfig(
            train_bars=train_bars,
            test_bars=test_bars,
            step_bars=step_bars,
            folds=folds,
        )
        runner = self.runner or WalkForwardRunner(
            splitter=WalkForwardSplitter(data_service=self.data_service),
            pipeline=self.pipeline,
        )
        run_result = runner.run(
            frame=frame,
            asof_timestamp=asof_timestamp,
            split_config=split_config,
        )
        self.last_run = run_result
        return run_result
