"""Control panel component for dataset selection and run actions."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from app.data_catalog import DataCatalogService


@dataclass(slots=True)
class ControlPanelOutput:
    """User actions emitted from control panel."""

    run_requested: bool
    refresh_requested: bool


def render_control_panel(catalog: DataCatalogService) -> ControlPanelOutput:
    """Render top control panel with dataset and run settings."""

    st.subheader("Control Panel")
    symbols = catalog.list_available_symbols()
    if not symbols:
        st.error("No datasets found. Place files like XAUUSD_30m.csv under data/.")
        return ControlPanelOutput(run_requested=False, refresh_requested=False)

    if st.session_state["ui_symbol"] not in symbols:
        st.session_state["ui_symbol"] = symbols[0]
    symbol = st.selectbox("Symbol", options=symbols, key="ui_symbol")

    timeframes = catalog.list_available_timeframes(symbol)
    if not timeframes:
        st.warning(f"No timeframe found for symbol {symbol}.")
        return ControlPanelOutput(run_requested=False, refresh_requested=False)

    if st.session_state["ui_timeframe"] not in timeframes:
        st.session_state["ui_timeframe"] = timeframes[0]
    timeframe = st.selectbox("Timeframe", options=timeframes, key="ui_timeframe")

    entry = catalog.get_dataset(symbol=symbol, timeframe=timeframe)
    st.caption(f"Dataset: `{entry.file_path}` | type={entry.file_type} | delimiter={entry.delimiter!r}")

    settings_cols = st.columns(5)
    with settings_cols[0]:
        st.number_input(
            "Max Generations",
            min_value=1,
            max_value=1000,
            step=1,
            key="ui_max_generations",
        )
    with settings_cols[1]:
        st.number_input(
            "Max Candidates",
            min_value=1,
            max_value=5000,
            step=1,
            key="ui_max_candidates",
        )
    with settings_cols[2]:
        st.number_input(
            "Recent Bars Window",
            min_value=50,
            max_value=20000,
            step=50,
            key="ui_recent_bars",
        )
    with settings_cols[3]:
        st.checkbox("Auto Refresh", key="ui_auto_refresh")
    with settings_cols[4]:
        st.number_input(
            "Refresh (sec)",
            min_value=1,
            max_value=60,
            step=1,
            key="ui_refresh_interval_seconds",
            disabled=not bool(st.session_state.get("ui_auto_refresh", True)),
        )

    action_cols = st.columns([1, 1, 4])
    with action_cols[0]:
        run_requested = st.button("Run Optimization", type="primary", use_container_width=True)
    with action_cols[1]:
        refresh_requested = st.button("Refresh", use_container_width=True)
    with action_cols[2]:
        st.caption("Run starts in background and status/table update on refresh.")

    return ControlPanelOutput(
        run_requested=bool(run_requested),
        refresh_requested=bool(refresh_requested),
    )
