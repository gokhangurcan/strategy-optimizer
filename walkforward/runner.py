"""Walk-forward runner: split -> evaluate fold -> summarize OOS."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Mapping

from app.pandas_compat import pd
from app.utils import parse_datetime
from walkforward.report import WalkForwardReport, WalkForwardReportBuilder
from walkforward.rolling_windows import RollingWindowManager, WalkForwardWindow
from walkforward.splitter import WalkForwardSplitConfig, WalkForwardSplitter
from walkforward.models import WalkForwardFoldResult

FoldEvaluator = Callable[[WalkForwardWindow], Mapping[str, Any]]


@dataclass(slots=True)
class WalkForwardRunResult:
    """Output bundle for one walk-forward execution."""

    asof_timestamp: datetime
    fold_results: list[WalkForwardFoldResult]
    report: WalkForwardReport
    executed_folds: int
    skipped_folds: int
    config_snapshot: dict[str, int]


@dataclass(slots=True)
class WalkForwardRunner:
    """Execute walk-forward research cycles with optional pipeline evaluator."""

    splitter: WalkForwardSplitter = field(default_factory=WalkForwardSplitter)
    windows: RollingWindowManager = field(default_factory=RollingWindowManager)
    report_builder: WalkForwardReportBuilder = field(default_factory=WalkForwardReportBuilder)
    fold_evaluator: FoldEvaluator | None = None
    pipeline: Any | None = None

    def run(
        self,
        *,
        frame: pd.DataFrame,
        asof_timestamp: datetime,
        split_config: WalkForwardSplitConfig,
    ) -> WalkForwardRunResult:
        """Run walk-forward cycle and return fold-level + summary outputs."""

        asof = parse_datetime(asof_timestamp, default_tz="UTC")
        slices = self.splitter.split(frame=frame, config=split_config)
        windows = self.windows.build(slices)

        fold_results: list[WalkForwardFoldResult] = []
        skipped_folds = 0
        for window in windows:
            if window.test_end > asof:
                skipped_folds += 1
                continue
            payload = self._evaluate_fold(window)
            fold_result = self.report_builder.build_fold_result(window=window, evaluation_payload=payload)
            fold_results.append(fold_result)

        report = self.report_builder.build_report(
            fold_results=fold_results,
            metadata={
                "asof_timestamp": asof.isoformat(),
                "requested_folds": split_config.folds,
                "total_generated_folds": len(windows),
                "executed_folds": len(fold_results),
                "skipped_folds": skipped_folds,
            },
        )
        return WalkForwardRunResult(
            asof_timestamp=asof,
            fold_results=fold_results,
            report=report,
            executed_folds=len(fold_results),
            skipped_folds=skipped_folds,
            config_snapshot={
                "train_bars": split_config.train_bars,
                "test_bars": split_config.test_bars,
                "step_bars": split_config.step_bars,
                "folds": split_config.folds,
            },
        )

    def _evaluate_fold(self, window: WalkForwardWindow) -> Mapping[str, Any]:
        """Evaluate one fold using explicit evaluator, pipeline, or fallback."""

        if self.fold_evaluator is not None:
            return dict(self.fold_evaluator(window))

        if self.pipeline is not None and hasattr(self.pipeline, "run_once"):
            try:
                output = self.pipeline.run_once(asof_timestamp=window.test_end)
                if isinstance(output, Mapping):
                    return dict(output)
            except NotImplementedError:
                pass

        return {
            "winner_ids": [],
            "oos_metrics": {
                "oos_return": self._fallback_oos_return(window),
                "oos_net_pnl": self._fallback_oos_net_pnl(window),
                "oos_trade_count": 0.0,
            },
        }

    def _fallback_oos_return(self, window: WalkForwardWindow) -> float:
        """Fallback OOS return from test close series."""

        if "close" not in window.test_df.columns or len(window.test_df) < 2:
            return 0.0
        first = float(window.test_df["close"].iloc[0])
        last = float(window.test_df["close"].iloc[-1])
        if first == 0.0:
            return 0.0
        return (last / first) - 1.0

    def _fallback_oos_net_pnl(self, window: WalkForwardWindow) -> float:
        """Fallback OOS net pnl from close delta."""

        if "close" not in window.test_df.columns or len(window.test_df) < 2:
            return 0.0
        first = float(window.test_df["close"].iloc[0])
        last = float(window.test_df["close"].iloc[-1])
        return last - first
