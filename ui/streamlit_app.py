"""Streamlit entrypoint for local strategy optimizer research dashboard."""

from __future__ import annotations

import time

import streamlit as st

from ui.layout import render_dashboard
from ui.state import get_service_context, initialize_page, initialize_session_state


def main() -> None:
    """Run dashboard app."""

    initialize_page()
    initialize_session_state()

    with st.sidebar:
        st.header("App Settings")
        st.text_input("Config Path", key="ui_config_path")
        st.text_input("Override Path", key="ui_override_path", placeholder="optional")
        st.caption("UI uses app/data_catalog + app/run_manager + query/detail services.")

    override = st.session_state["ui_override_path"].strip() or None
    context = get_service_context(
        config_path=st.session_state["ui_config_path"],
        override_path=override,
    )
    result = render_dashboard(context)

    if bool(st.session_state.get("ui_auto_refresh", False)):
        status = result.status
        if status is not None and status.status == "running":
            interval = max(1, int(st.session_state.get("ui_refresh_interval_seconds", 3)))
            time.sleep(interval)
            st.rerun()


if __name__ == "__main__":
    main()
