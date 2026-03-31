"""Trade report component with sortable table and CSV export."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from typing import Any

import streamlit as st

from app.models import TradeReportRow
from app.pandas_compat import pd


def render_trade_report(trades: list[TradeReportRow], *, strategy_id: str | None) -> None:
    """Render trade-by-trade report table."""

    st.subheader("Trade Report")
    if not strategy_id:
        st.info("Select a strategy to view trade report.")
        return
    if not trades:
        st.info("No trade records for selected strategy.")
        return

    records = [_to_trade_record(item) for item in trades]
    frame = pd.DataFrame(records)

    st.download_button(
        label="Export CSV",
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name=f"{strategy_id}_trade_report.csv",
        mime="text/csv",
    )
    st.dataframe(frame, use_container_width=True, hide_index=True)


def _to_trade_record(row: TradeReportRow) -> dict[str, Any]:
    """Convert trade dataclass to UI table row."""

    payload = asdict(row)
    payload["direction"] = payload.pop("side")
    payload["entry_time"] = _to_iso(payload.pop("entry_ts"))
    payload["exit_time"] = _to_iso(payload.pop("exit_ts"))
    payload["entry_price"] = payload.pop("entry_px")
    payload["exit_price"] = payload.pop("exit_px")
    payload["pnl_abs"] = payload.pop("net_pnl")
    payload["pnl_pct"] = payload.pop("return_pct")
    payload["bars_held"] = payload.pop("holding_bars")
    return {
        "trade_id": payload.get("trade_id"),
        "direction": payload.get("direction"),
        "entry_time": payload.get("entry_time"),
        "entry_price": payload.get("entry_price"),
        "exit_time": payload.get("exit_time"),
        "exit_price": payload.get("exit_price"),
        "stop_price": payload.get("stop_price"),
        "take_profit_price": payload.get("take_profit_price"),
        "pnl_abs": payload.get("pnl_abs"),
        "pnl_pct": payload.get("pnl_pct"),
        "bars_held": payload.get("bars_held"),
        "exit_reason": payload.get("exit_reason"),
        "regime_at_entry": payload.get("regime_at_entry"),
        "rule_trigger_summary": payload.get("rule_trigger_summary"),
    }


def _to_iso(value: datetime) -> str:
    """Serialize datetime value for tabular view."""

    return value.isoformat()
