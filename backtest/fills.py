"""Fill pricing and transaction-cost helpers."""

from __future__ import annotations

from datetime import datetime

from backtest.models import Fill, FillAction, PositionSide


def apply_slippage(price: float, *, side: PositionSide, action: FillAction, slippage_bps: float) -> float:
    """Return slippage-adjusted fill price."""

    if price <= 0:
        raise ValueError("Price must be positive.")
    if slippage_bps < 0:
        raise ValueError("slippage_bps must be >= 0.")

    slip = slippage_bps / 10_000.0
    if side == "long":
        factor = 1.0 + slip if action == "entry" else 1.0 - slip
    else:
        factor = 1.0 - slip if action == "entry" else 1.0 + slip
    return price * factor


def compute_fee(price: float, qty: float, fee_rate: float) -> float:
    """Compute absolute transaction fee on notional value."""

    if fee_rate < 0:
        raise ValueError("fee_rate must be >= 0.")
    return abs(price * qty) * fee_rate


def build_fill(
    *,
    strategy_id: str,
    position_id: str,
    timestamp: datetime,
    bar_index: int,
    side: PositionSide,
    action: FillAction,
    qty: float,
    raw_price: float,
    fee_rate: float,
    slippage_bps: float,
    reason: str,
) -> Fill:
    """Create deterministic fill record from raw market price."""

    fill_price = apply_slippage(raw_price, side=side, action=action, slippage_bps=slippage_bps)
    fee_paid = compute_fee(fill_price, qty, fee_rate)
    notional = abs(fill_price * qty)
    return Fill(
        strategy_id=strategy_id,
        position_id=position_id,
        timestamp=timestamp,
        bar_index=bar_index,
        side=side,
        action=action,
        reason=reason,
        qty=float(qty),
        price=float(fill_price),
        notional=float(notional),
        fee_paid=float(fee_paid),
        slippage_bps=float(slippage_bps),
    )

