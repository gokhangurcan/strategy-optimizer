"""Walk-forward research layer tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import unittest

from app.pandas_compat import pd
from data.data_segmenter import OHLCVDataSegmenter
from data.models import CleaningReport, DataPreparationResult, ValidationReport
from walkforward.runner import WalkForwardRunner
from walkforward.splitter import WalkForwardSplitConfig, WalkForwardSplitter
from walkforward.workflow import WalkForwardWorkflow


def _build_frame(rows: int = 80) -> pd.DataFrame:
    """Create deterministic OHLCV test frame."""

    ts = pd.date_range(start="2026-01-01", periods=rows, freq="h", tz="UTC")
    close = pd.Series(range(100, 100 + rows), dtype=float)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": close - 0.3,
            "high": close + 0.6,
            "low": close - 0.8,
            "close": close,
            "volume": 1000.0,
        }
    )


@dataclass(slots=True)
class _DummyDataCfg:
    symbol: str = "BTCUSDT"
    timeframe: str = "1h"


@dataclass(slots=True)
class _DummyPipelineCfg:
    data: _DummyDataCfg = field(default_factory=_DummyDataCfg)


@dataclass(slots=True)
class _DummyPipeline:
    """Pipeline stub for walk-forward integration tests."""

    config: _DummyPipelineCfg = field(default_factory=_DummyPipelineCfg)

    def run_once(self, asof_timestamp: datetime) -> dict[str, object]:
        _ = asof_timestamp
        return {
            "winner_ids": ["strategy_a", "strategy_b"],
            "oos_metrics": {"oos_return": 0.015, "oos_net_pnl": 12.0, "oos_trade_count": 4},
        }


@dataclass(slots=True)
class _DummyDataService:
    """Data-service stub with real segmenter behavior."""

    frame: pd.DataFrame
    segmenter: OHLCVDataSegmenter = field(default_factory=OHLCVDataSegmenter)

    def load_clean_validate(self, symbol: str, timeframe: str) -> DataPreparationResult:
        _ = symbol
        _ = timeframe
        return DataPreparationResult(
            cleaned_frame=self.frame,
            cleaning_report=CleaningReport(rows_before=len(self.frame), rows_after=len(self.frame)),
            validation_report=ValidationReport(
                is_valid=True,
                required_columns_ok=True,
                ohlc_sanity_ok=True,
                monotonic_timestamp_ok=True,
            ),
        )

    def build_walkforward_slices(
        self,
        frame: pd.DataFrame,
        train_bars: int,
        test_bars: int,
        step_bars: int,
        folds: int,
    ):
        return self.segmenter.split_walkforward(
            frame=frame,
            train_bars=train_bars,
            test_bars=test_bars,
            step_bars=step_bars,
            folds=folds,
        )


class WalkForwardLayerTest(unittest.TestCase):
    """Coverage for splitter, runner, and workflow integration."""

    def test_splitter_and_runner_build_fold_results(self) -> None:
        """Runner should execute walk-forward folds and return OOS summary."""

        frame = _build_frame(80)
        config = WalkForwardSplitConfig(train_bars=30, test_bars=10, step_bars=10, folds=4)
        splitter = WalkForwardSplitter()
        runner = WalkForwardRunner(splitter=splitter)
        result = runner.run(
            frame=frame,
            asof_timestamp=frame["timestamp"].iloc[-1].to_pydatetime(),
            split_config=config,
        )

        self.assertGreater(len(result.fold_results), 0)
        self.assertIsNotNone(result.report.summary)
        assert result.report.summary is not None
        self.assertGreaterEqual(result.report.summary.fold_count, 1)
        self.assertIn("requested_folds", result.report.metadata)

    def test_runner_uses_pipeline_payload_when_available(self) -> None:
        """Runner should use pipeline run output for winner ids and OOS metrics."""

        frame = _build_frame(70)
        runner = WalkForwardRunner(pipeline=_DummyPipeline())
        result = runner.run(
            frame=frame,
            asof_timestamp=frame["timestamp"].iloc[-1].to_pydatetime(),
            split_config=WalkForwardSplitConfig(train_bars=25, test_bars=10, step_bars=10, folds=3),
        )
        self.assertGreater(len(result.fold_results), 0)
        fold = result.fold_results[0]
        self.assertEqual(sorted(fold.winner_ids), ["strategy_a", "strategy_b"])
        self.assertAlmostEqual(fold.diagnostics["oos_return"], 0.015, places=6)

    def test_workflow_run_with_report_integration(self) -> None:
        """Workflow should integrate data loading, splits, fold run, and report summary."""

        frame = _build_frame(90)
        workflow = WalkForwardWorkflow(
            data_service=_DummyDataService(frame=frame),  # type: ignore[arg-type]
            pipeline=_DummyPipeline(),  # type: ignore[arg-type]
        )
        report = workflow.run_with_report(
            asof_timestamp=datetime(2026, 1, 4, tzinfo=timezone.utc),
            train_bars=30,
            test_bars=10,
            step_bars=10,
            folds=4,
        )
        self.assertGreaterEqual(report.executed_folds, 1)
        self.assertIsNotNone(report.report.summary)
        self.assertIsNotNone(workflow.last_run)


if __name__ == "__main__":
    unittest.main()
