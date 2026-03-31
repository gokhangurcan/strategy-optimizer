"""Consistency-focused metric computation."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp
from statistics import mean, pstdev

from backtest.models import BacktestResult


@dataclass(slots=True)
class ConsistencyMetricsCalculator:
    """Compute segment-level consistency and OOS-style metrics."""

    segment_count: int = 4

    def compute(self, result: BacktestResult) -> dict[str, float]:
        """Return consistency metrics from equity/trade return segments."""

        returns = self._return_series(result)
        if len(returns) < 2:
            return {
                "segment_consistency": 0.0,
                "positive_segment_ratio": 0.0,
                "oos_performance": 0.0,
            }

        segment_returns = self._segment_returns(returns=returns, segment_count=self.segment_count)
        if not segment_returns:
            return {
                "segment_consistency": 0.0,
                "positive_segment_ratio": 0.0,
                "oos_performance": 0.0,
            }

        positive_segment_ratio = sum(1 for value in segment_returns if value > 0) / len(segment_returns)
        segment_consistency = self._consistency_score(segment_returns)
        oos_performance = segment_returns[-1]

        return {
            "segment_consistency": float(segment_consistency),
            "positive_segment_ratio": float(positive_segment_ratio),
            "oos_performance": float(oos_performance),
        }

    def _return_series(self, result: BacktestResult) -> list[float]:
        """Build return sequence from equity or trade-level fallback."""

        if result.equity_curve is not None and hasattr(result.equity_curve, "empty") and not result.equity_curve.empty:
            changes = result.equity_curve.pct_change().dropna()
            return [float(value) for value in changes]
        return [float(trade.return_pct) for trade in result.trade_log]

    def _segment_returns(self, *, returns: list[float], segment_count: int) -> list[float]:
        """Split return sequence into equal segments and compound each segment."""

        count = max(1, min(segment_count, len(returns)))
        segment_returns: list[float] = []
        for idx in range(count):
            start = (idx * len(returns)) // count
            end = ((idx + 1) * len(returns)) // count
            chunk = returns[start:end]
            if not chunk:
                continue
            cumulative = 1.0
            for value in chunk:
                cumulative *= 1.0 + value
            segment_returns.append(cumulative - 1.0)
        return segment_returns

    def _consistency_score(self, segment_returns: list[float]) -> float:
        """Convert segment return dispersion into [0, 1] consistency score."""

        if len(segment_returns) <= 1:
            return 1.0
        avg = mean(segment_returns)
        dispersion = pstdev(segment_returns)
        denominator = abs(avg) + 1e-9
        cv = dispersion / denominator
        return max(0.0, min(1.0, exp(-cv)))

