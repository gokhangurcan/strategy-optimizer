"""Sample-quality metric computation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from backtest.models import BacktestResult


@dataclass(slots=True)
class SampleQualityMetricsCalculator:
    """Compute sample-quality metrics for hard filtering and scoring."""

    target_trade_count: int = 80
    target_trades_per_day: float = 2.0

    def compute(self, result: BacktestResult, *, total_trades: int, win_rate: float) -> dict[str, float]:
        """Return sample-quality metrics."""

        trade_count_score = min(1.0, total_trades / max(self.target_trade_count, 1))
        density_score = self._trade_density_score(result=result, total_trades=total_trades)
        outcome_balance_score = max(0.0, 1.0 - abs(win_rate - 0.5) * 2.0)

        sample_quality = (
            0.6 * trade_count_score
            + 0.25 * density_score
            + 0.15 * outcome_balance_score
        )
        return {
            "sample_quality": float(max(0.0, min(1.0, sample_quality))),
            "trade_count_score": float(trade_count_score),
            "density_score": float(density_score),
            "outcome_balance_score": float(outcome_balance_score),
        }

    def _trade_density_score(self, *, result: BacktestResult, total_trades: int) -> float:
        """Compute trades-per-day based quality score."""

        if total_trades <= 0:
            return 0.0

        if result.equity_curve is not None and hasattr(result.equity_curve, "empty") and not result.equity_curve.empty:
            start = result.equity_curve.index.min()
            end = result.equity_curve.index.max()
            days = max(1.0 / 24.0, self._duration_days(start=start.to_pydatetime() if hasattr(start, "to_pydatetime") else start, end=end.to_pydatetime() if hasattr(end, "to_pydatetime") else end))
        elif result.trade_log:
            start = min(trade.entry_ts for trade in result.trade_log)
            end = max(trade.exit_ts for trade in result.trade_log)
            days = max(1.0 / 24.0, self._duration_days(start=start, end=end))
        else:
            return 0.0

        trades_per_day = total_trades / days
        return max(0.0, min(1.0, trades_per_day / max(self.target_trades_per_day, 1e-9)))

    def _duration_days(self, *, start: datetime, end: datetime) -> float:
        """Return positive duration in days."""

        seconds = max(0.0, (end - start).total_seconds())
        return seconds / 86_400.0

