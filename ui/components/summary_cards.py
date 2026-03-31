"""Summary metric cards for current strategy table snapshot."""

from __future__ import annotations

from statistics import mean

import streamlit as st

from app.models import OptimizationRunStatus, StrategyTableRow
from ui.formatters import format_float, format_percent


def render_summary_cards(rows: list[StrategyTableRow], status: OptimizationRunStatus | None) -> None:
    """Render compact summary cards below status panel."""

    st.subheader("Summary")
    if not rows:
        st.info("No strategy rows available yet.")
        return

    top = rows[0]
    avg_score = float(mean([row.final_score for row in rows]))
    total_trades = int(sum(row.total_trades for row in rows))
    avg_win_rate = float(mean([row.win_rate for row in rows]))

    cols = st.columns(5)
    cols[0].metric("Strategies", str(len(rows)))
    cols[1].metric("Top Strategy", top.strategy_id)
    cols[2].metric("Top Final Score", format_float(top.final_score, precision=6))
    cols[3].metric("Average Final Score", format_float(avg_score, precision=6))
    cols[4].metric("Total Trades", str(total_trades))

    cols2 = st.columns(4)
    cols2[0].metric("Avg Win Rate", format_percent(avg_win_rate))
    cols2[1].metric("Top Net Profit", format_float(top.net_profit, precision=2))
    cols2[2].metric("Top Profit Factor", format_float(top.profit_factor, precision=3))
    if status is None:
        cols2[3].metric("Run", "-")
    else:
        cols2[3].metric("Run Status", status.status)
