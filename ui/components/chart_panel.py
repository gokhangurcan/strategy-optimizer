"""Candlestick chart + trade overlay component."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

import streamlit as st

from app.models import ChartOverlayTrade
from app.pandas_compat import pd


def render_chart_panel(
    *,
    bars: list[dict[str, Any]],
    overlays: list[ChartOverlayTrade],
    symbol: str,
    timeframe: str,
) -> None:
    """Render candlestick chart with strategy trade overlays."""

    st.subheader("Chart + Trade Overlay")
    if not bars:
        st.info("No chart bars available.")
        return

    try:
        import plotly.graph_objects as go
    except ImportError:
        st.error("Plotly is required for chart rendering. Install with: pip install plotly")
        return

    frame = pd.DataFrame(bars).copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp")

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=frame["timestamp"],
            open=frame["open"],
            high=frame["high"],
            low=frame["low"],
            close=frame["close"],
            name=f"{symbol} {timeframe}",
        )
    )

    normalized = [_normalize_overlay(item) for item in overlays]
    normalized = [item for item in normalized if item is not None]
    if normalized:
        long_entries_x: list[Any] = []
        long_entries_y: list[float] = []
        short_entries_x: list[Any] = []
        short_entries_y: list[float] = []
        exits_x: list[Any] = []
        exits_y: list[float] = []
        shapes: list[dict[str, Any]] = []

        for item in normalized:
            side = str(item["side"]).lower()
            if side == "long":
                long_entries_x.append(item["entry_ts"])
                long_entries_y.append(float(item["entry_px"]))
            else:
                short_entries_x.append(item["entry_ts"])
                short_entries_y.append(float(item["entry_px"]))
            exits_x.append(item["exit_ts"])
            exits_y.append(float(item["exit_px"]))

            pnl = float(item["net_pnl"])
            shapes.append(
                {
                    "type": "line",
                    "xref": "x",
                    "yref": "y",
                    "x0": item["entry_ts"],
                    "y0": float(item["entry_px"]),
                    "x1": item["exit_ts"],
                    "y1": float(item["exit_px"]),
                    "line": {
                        "color": "#2ca02c" if pnl >= 0 else "#d62728",
                        "width": 1,
                        "dash": "dot",
                    },
                }
            )

        if long_entries_x:
            fig.add_trace(
                go.Scatter(
                    x=long_entries_x,
                    y=long_entries_y,
                    mode="markers",
                    marker={"symbol": "triangle-up", "size": 10, "color": "#2ca02c"},
                    name="Long Entry",
                )
            )
        if short_entries_x:
            fig.add_trace(
                go.Scatter(
                    x=short_entries_x,
                    y=short_entries_y,
                    mode="markers",
                    marker={"symbol": "triangle-down", "size": 10, "color": "#d62728"},
                    name="Short Entry",
                )
            )
        if exits_x:
            fig.add_trace(
                go.Scatter(
                    x=exits_x,
                    y=exits_y,
                    mode="markers",
                    marker={"symbol": "x", "size": 8, "color": "#1f77b4"},
                    name="Exit",
                )
            )

        fig.update_layout(shapes=shapes)
        _render_equity_curve(normalized)

    fig.update_layout(
        height=560,
        xaxis_title="Time",
        yaxis_title="Price",
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
        legend={"orientation": "h", "y": 1.02, "x": 0},
    )
    st.plotly_chart(fig, use_container_width=True)


def _normalize_overlay(item: Any) -> dict[str, Any] | None:
    """Normalize overlay dataclass/dict into one dictionary."""

    if is_dataclass(item):
        payload = asdict(item)
    elif isinstance(item, dict):
        payload = dict(item)
    else:
        return None
    for key in ("entry_ts", "exit_ts"):
        value = payload.get(key)
        if value is None:
            return None
        payload[key] = pd.to_datetime(value, errors="coerce")
    if pd.isna(payload["entry_ts"]) or pd.isna(payload["exit_ts"]):
        return None
    return payload


def _render_equity_curve(trades: list[dict[str, Any]]) -> None:
    """Render simple cumulative PnL curve derived from trade overlays."""

    if not trades:
        return
    sorted_trades = sorted(trades, key=lambda item: item["exit_ts"])
    cumulative = []
    equity = 0.0
    for item in sorted_trades:
        equity += float(item["net_pnl"])
        cumulative.append({"exit_ts": item["exit_ts"], "equity_pnl": equity})
    frame = pd.DataFrame(cumulative)
    if frame.empty:
        return
    st.caption("Equity Curve (cumulative net PnL)")
    st.line_chart(frame.set_index("exit_ts")["equity_pnl"], use_container_width=True)
