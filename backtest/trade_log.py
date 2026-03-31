"""Trade/fill logging and equity analytics helpers."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.pandas_compat import pd
from backtest.models import BacktestSummary, Fill, TradeResult


@dataclass(slots=True)
class TradeLedger:
    """In-memory ledger for deterministic backtest outputs."""

    initial_capital: float
    trades: list[TradeResult] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    _equity_points: list[tuple[pd.Timestamp, float]] = field(default_factory=list)

    def record_fill(self, fill: Fill) -> None:
        """Append one fill record."""

        self.fills.append(fill)

    def record_trade(self, trade: TradeResult) -> None:
        """Append one closed trade record."""

        self.trades.append(trade)

    def snapshot_equity(self, *, timestamp: pd.Timestamp, equity: float) -> None:
        """Append one timestamped equity point."""

        self._equity_points.append((timestamp, float(equity)))

    def build_equity_curve(self) -> pd.Series:
        """Build equity curve series indexed by timestamp."""

        if not self._equity_points:
            return pd.Series(dtype=float)

        timestamps = [item[0] for item in self._equity_points]
        values = [item[1] for item in self._equity_points]
        series = pd.Series(values, index=pd.DatetimeIndex(timestamps), dtype=float)
        return series.sort_index()

    def build_drawdown_curve(self) -> pd.Series:
        """Build drawdown curve from equity curve."""

        equity = self.build_equity_curve()
        if equity.empty:
            return pd.Series(dtype=float)
        running_max = equity.cummax()
        return (equity / running_max) - 1.0

    def build_summary(self) -> BacktestSummary:
        """Compute summary metrics from recorded trades and equity path."""

        equity = self.build_equity_curve()
        drawdown = self.build_drawdown_curve()
        final_equity = float(equity.iloc[-1]) if not equity.empty else float(self.initial_capital)
        total_return_pct = ((final_equity / self.initial_capital) - 1.0) if self.initial_capital > 0 else 0.0

        gross_pnl = sum(trade.gross_pnl for trade in self.trades)
        net_pnl = sum(trade.net_pnl for trade in self.trades)
        total_fees = sum(trade.fees_paid for trade in self.trades)
        long_count = sum(1 for trade in self.trades if trade.side == "long")
        short_count = sum(1 for trade in self.trades if trade.side == "short")

        winners = [trade for trade in self.trades if trade.net_pnl > 0]
        losers = [trade for trade in self.trades if trade.net_pnl < 0]
        trade_count = len(self.trades)
        win_rate = (len(winners) / trade_count) if trade_count > 0 else 0.0

        gross_win = sum(trade.net_pnl for trade in winners)
        gross_loss_abs = abs(sum(trade.net_pnl for trade in losers))
        profit_factor = (gross_win / gross_loss_abs) if gross_loss_abs > 0 else (float("inf") if gross_win > 0 else 0.0)
        max_drawdown_pct = float(abs(drawdown.min())) if not drawdown.empty else 0.0

        return BacktestSummary(
            final_equity=final_equity,
            total_return_pct=float(total_return_pct),
            net_pnl=float(net_pnl),
            gross_pnl=float(gross_pnl),
            total_fees=float(total_fees),
            max_drawdown_pct=max_drawdown_pct,
            trade_count=trade_count,
            win_rate=float(win_rate),
            profit_factor=float(profit_factor),
            long_count=long_count,
            short_count=short_count,
        )

