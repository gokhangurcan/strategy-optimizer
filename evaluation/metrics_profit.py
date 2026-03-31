"""Profitability-focused metric computation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from backtest.models import BacktestResult, TradeResult


@dataclass(slots=True)
class ProfitabilityMetricsCalculator:
    """Compute profitability metrics from backtest trades/equity."""

    def compute(self, result: BacktestResult) -> dict[str, float | int]:
        """Return profitability metrics as flat mapping."""

        trades = result.trade_log
        total_trades = len(trades)

        net_profit = sum(float(trade.net_pnl) for trade in trades)
        gross_profit = sum(float(trade.net_pnl) for trade in trades if trade.net_pnl > 0)
        gross_loss_abs = abs(sum(float(trade.net_pnl) for trade in trades if trade.net_pnl < 0))

        win_trades = [trade for trade in trades if trade.net_pnl > 0]
        loss_trades = [trade for trade in trades if trade.net_pnl < 0]

        win_rate = (len(win_trades) / total_trades) if total_trades > 0 else 0.0
        average_trade = (net_profit / total_trades) if total_trades > 0 else 0.0
        average_trade_return = self._mean([trade.return_pct for trade in trades], default=0.0)

        average_win = self._mean([trade.net_pnl for trade in win_trades], default=0.0)
        average_loss = self._mean([trade.net_pnl for trade in loss_trades], default=0.0)
        expectancy = self._expectancy_ratio(win_rate=win_rate, average_win=average_win, average_loss=average_loss)

        profit_factor = (gross_profit / gross_loss_abs) if gross_loss_abs > 0 else (float("inf") if gross_profit > 0 else 0.0)
        total_return = self._total_return(result=result, net_profit=net_profit)

        metrics: dict[str, float | int] = {
            "net_profit": float(net_profit),
            "total_return": float(total_return),
            "profit_factor": float(profit_factor),
            "expectancy": float(expectancy),
            "win_rate": float(win_rate),
            "average_trade": float(average_trade),
            "average_trade_return": float(average_trade_return),
            "total_trades": total_trades,
            "gross_profit": float(gross_profit),
            "gross_loss_abs": float(gross_loss_abs),
            "average_win": float(average_win),
            "average_loss": float(average_loss),
        }
        return metrics

    def _total_return(self, *, result: BacktestResult, net_profit: float) -> float:
        """Resolve total return from summary/equity or fallback to initial capital."""

        summary = result.summary
        if "total_return_pct" in summary:
            value = float(summary["total_return_pct"])
            if isfinite(value):
                return value

        if result.equity_curve is not None and hasattr(result.equity_curve, "empty") and not result.equity_curve.empty:
            initial = result.settings.initial_capital
            final_equity = float(result.equity_curve.iloc[-1])
            if initial > 0:
                return (final_equity / initial) - 1.0

        initial_capital = result.settings.initial_capital
        if initial_capital <= 0:
            return 0.0
        return net_profit / initial_capital

    def _expectancy_ratio(self, *, win_rate: float, average_win: float, average_loss: float) -> float:
        """Return expectancy in R-multiple form (loss-normalized)."""

        loss_abs = abs(average_loss)
        if loss_abs <= 0:
            return 1.0 if average_win > 0 else 0.0
        reward_to_risk = average_win / loss_abs
        return (win_rate * reward_to_risk) - (1.0 - win_rate)

    def _mean(self, values: list[float], *, default: float) -> float:
        """Return deterministic arithmetic mean with fallback."""

        if not values:
            return default
        return float(sum(values) / len(values))

