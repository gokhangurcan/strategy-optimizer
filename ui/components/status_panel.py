"""Optimization status panel component."""

from __future__ import annotations

from datetime import datetime, timezone

import streamlit as st

from app.models import OptimizationRunStatus
from ui.formatters import format_datetime, format_elapsed, format_float


def render_status_panel(status: OptimizationRunStatus | None) -> None:
    """Render current optimizer run status."""

    st.subheader("Optimization Status")
    if status is None:
        st.info("No active run. Select symbol/timeframe and click Run Optimization.")
        return

    elapsed = format_elapsed(status.start_time, status.end_time)
    cols = st.columns(6)
    cols[0].metric("Run ID", status.run_id)
    cols[1].metric("Symbol", status.symbol)
    cols[2].metric("Timeframe", status.timeframe)
    cols[3].metric("Stage", status.current_stage)
    cols[4].metric("Generation", str(status.current_generation))
    cols[5].metric("Run Status", status.status)

    cols2 = st.columns(6)
    cols2[0].metric("Tested Strategies", str(status.tested_strategy_count))
    cols2[1].metric("Best Score", format_float(status.best_score_so_far, precision=6))
    cols2[2].metric("Started", format_datetime(status.start_time))
    cols2[3].metric("Last Updated", format_datetime(status.last_updated))
    cols2[4].metric("Elapsed", elapsed)
    cols2[5].metric("Now (UTC)", datetime.now(timezone.utc).strftime("%H:%M:%S"))

    if status.error:
        st.error(status.error)
    elif status.message:
        st.caption(status.message)
