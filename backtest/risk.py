"""Position sizing hooks for backtest engine."""

from __future__ import annotations

from dataclasses import dataclass

from backtest.models import BacktestSettings


@dataclass(slots=True, frozen=True)
class PositionSizingContext:
    """Inputs required for deterministic position sizing."""

    equity: float
    available_cash: float
    entry_price: float
    leverage: float
    risk_fraction: float
    min_qty: float
    stop_distance: float | None = None


class PositionSizer:
    """Base hook for strategy-specific position sizing."""

    def size(self, ctx: PositionSizingContext) -> float:
        """Return quantity for a new position."""

        raise NotImplementedError


class FixedFractionalSizer(PositionSizer):
    """Simple fixed-fractional position sizing."""

    def __init__(self, use_stop_for_risk: bool = False) -> None:
        self.use_stop_for_risk = use_stop_for_risk

    def size(self, ctx: PositionSizingContext) -> float:
        """Compute quantity from risk fraction and optional stop distance."""

        if ctx.entry_price <= 0:
            return 0.0
        risk_capital = max(0.0, ctx.equity * ctx.risk_fraction)
        if risk_capital <= 0:
            return 0.0

        if self.use_stop_for_risk and ctx.stop_distance is not None and ctx.stop_distance > 0:
            qty = risk_capital / ctx.stop_distance
        else:
            notional_budget = risk_capital * ctx.leverage
            qty = notional_budget / ctx.entry_price

        if qty < ctx.min_qty:
            return 0.0
        return float(qty)


def build_sizer(settings: BacktestSettings) -> PositionSizer:
    """Resolve sizing implementation from backtest settings."""

    mode = settings.position_sizing.lower().strip()
    if mode in {"fixed_fractional", "fixed", "fractional"}:
        return FixedFractionalSizer(use_stop_for_risk=False)
    if mode in {"fixed_fractional_stop", "risk_based"}:
        return FixedFractionalSizer(use_stop_for_risk=True)
    raise ValueError(f"Unsupported position sizing mode: {settings.position_sizing!r}")

