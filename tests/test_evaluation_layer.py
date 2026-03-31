"""Unit tests for evaluation and scoring layer."""

from __future__ import annotations

from datetime import datetime, timezone
import unittest

from app.pandas_compat import pd
from backtest.models import BacktestResult, BacktestSettings, TradeResult
from evaluation.evaluator import StrategyEvaluator
from evaluation.quality_filters import HardQualityFilter, QualityFilterConfig
from evaluation.score import WeightedScoreEngine
from evaluation.scoring import EvaluationService, ScoringEngine
from evaluation.metrics import MetricsEngine


def _build_backtest_result(*, trade_count: int = 12) -> BacktestResult:
    """Build deterministic synthetic backtest result."""

    start = pd.Timestamp("2025-01-01T00:00:00Z")
    trades: list[TradeResult] = []
    equity_values = [10_000.0]
    current_equity = 10_000.0

    for idx in range(trade_count):
        entry_ts = (start + pd.Timedelta(hours=idx * 4)).to_pydatetime()
        exit_ts = (start + pd.Timedelta(hours=idx * 4 + 2)).to_pydatetime()
        pnl = 40.0 if idx % 3 != 0 else -25.0
        return_pct = pnl / current_equity
        current_equity += pnl
        equity_values.append(current_equity)
        trades.append(
            TradeResult(
                trade_id=f"t_{idx}",
                strategy_id="s_1",
                position_id=f"p_{idx}",
                side="long" if idx % 2 == 0 else "short",
                entry_ts=entry_ts,
                exit_ts=exit_ts,
                entry_bar_index=idx * 4,
                exit_bar_index=idx * 4 + 2,
                qty=1.0,
                entry_px=100.0,
                exit_px=101.0,
                gross_pnl=pnl,
                net_pnl=pnl,
                return_pct=return_pct,
                fees_paid=0.0,
                exit_reason="signal",
                holding_bars=2,
                leverage=1.0,
            )
        )

    index = pd.date_range(start=start, periods=len(equity_values), freq="4h", tz="UTC")
    equity_curve = pd.Series(equity_values, index=index, dtype=float)
    drawdown_curve = (equity_curve / equity_curve.cummax()) - 1.0

    return BacktestResult(
        strategy_id="s_1",
        asof_timestamp=datetime.now(timezone.utc),
        fold_id="fold_0",
        settings=BacktestSettings(initial_capital=10_000.0),
        trade_log=trades,
        fill_log=[],
        equity_curve=equity_curve,
        drawdown_curve=drawdown_curve,
        summary={},
        metadata={},
    )


class EvaluationLayerTest(unittest.TestCase):
    """Validate metrics, hard filters and weighted scoring."""

    def test_strategy_evaluator_returns_full_result(self) -> None:
        """Evaluator should produce metrics + quality + score payload."""

        result = _build_backtest_result(trade_count=24)
        evaluator = StrategyEvaluator.from_thresholds(
            score_weights={
                "profitability": 0.30,
                "risk": 0.25,
                "consistency": 0.20,
                "robustness": 0.15,
                "sample_quality": 0.10,
            },
            min_trade_count=10,
            min_profit_factor=1.0,
            max_drawdown=0.40,
        )

        evaluation = evaluator.evaluate(
            result=result,
            asof_timestamp=result.asof_timestamp,
            fold_id=result.fold_id,
        )
        self.assertGreater(evaluation.metrics.total_trades, 0)
        self.assertIn("profitability", evaluation.score_card.component_scores)
        self.assertGreaterEqual(evaluation.score_card.final_score, 0.0)
        self.assertLessEqual(evaluation.score_card.final_score, 1.0)

    def test_hard_quality_filter_blocks_low_sample(self) -> None:
        """Low trade count should fail hard filter and receive heavy score penalty."""

        result = _build_backtest_result(trade_count=4)
        evaluator = StrategyEvaluator.from_thresholds(
            score_weights={"profitability": 1.0},
            min_trade_count=20,
            min_profit_factor=1.0,
            max_drawdown=0.50,
        )
        evaluation = evaluator.evaluate(
            result=result,
            asof_timestamp=result.asof_timestamp,
            fold_id=result.fold_id,
        )
        self.assertFalse(evaluation.quality_filter.passed)
        self.assertLess(evaluation.score_card.final_score, evaluation.score_card.pre_filter_score)
        self.assertLessEqual(evaluation.score_card.final_score, 0.1)
        self.assertIn("min_total_trades", evaluation.quality_filter.reasons)

    def test_score_engine_normalizes_components(self) -> None:
        """Component scores should stay in [0, 1]."""

        result = _build_backtest_result(trade_count=20)
        evaluator = StrategyEvaluator()
        metrics = evaluator.compute_metrics(result)
        quality = HardQualityFilter(
            QualityFilterConfig(min_total_trades=1, min_profit_factor=0.1, max_drawdown=1.0)
        ).apply(metrics)
        score_card = WeightedScoreEngine().score(metrics, quality_filter=quality)

        for value in score_card.component_scores.values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_evaluation_service_backward_compatible_scorecard(self) -> None:
        """Legacy service API should still return `ScoreCard`."""

        result = _build_backtest_result(trade_count=18)
        service = EvaluationService(
            metrics_engine=MetricsEngine(),
            scoring_engine=ScoringEngine(
                score_weights={
                    "profitability": 0.30,
                    "risk": 0.25,
                    "consistency": 0.20,
                    "robustness": 0.15,
                    "sample_quality": 0.10,
                },
                min_trade_count=10,
                min_profit_factor=1.0,
                max_drawdown=0.5,
            ),
        )
        score_card = service.evaluate(
            result=result,
            asof_timestamp=result.asof_timestamp,
            fold_id=result.fold_id,
        )
        self.assertIn("profitability", score_card.component_scores)
        self.assertGreaterEqual(score_card.final_score, 0.0)
        self.assertLessEqual(score_card.final_score, 1.0)


if __name__ == "__main__":
    unittest.main()
