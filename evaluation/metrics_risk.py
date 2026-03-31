"""Risk-focused metric computation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from backtest.models import BacktestResult


@dataclass(slots=True)
class RiskMetricsCalculator:
    """Compute drawdown and recovery-style metrics."""

    def compute(
        self,
        result: BacktestResult,
        *,
        net_profit: float,
        total_return: float,
    ) -> dict[str, float]:
        """Return risk metrics as flat mapping."""

        max_drawdown = self._max_drawdown(result)
        if max_drawdown <= 0:
            recovery_factor = 10.0 if net_profit > 0 else 0.0
        else:
            recovery_factor = total_return / max_drawdown

        return {
            "max_drawdown": float(max_drawdown),
            "recovery_factor": float(recovery_factor),
        }

    def _max_drawdown(self, result: BacktestResult) -> float:
        """Resolve max drawdown from curve, summary, or fallback."""

        if result.drawdown_curve is not None and hasattr(result.drawdown_curve, "empty") and not result.drawdown_curve.empty:
            value = abs(float(result.drawdown_curve.min()))
            if isfinite(value):
                return max(0.0, value)

        if "max_drawdown_pct" in result.summary:
            value = abs(float(result.summary["max_drawdown_pct"]))
            if isfinite(value):
                return max(0.0, value)
        return 0.0

