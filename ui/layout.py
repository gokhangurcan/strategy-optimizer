"""Dashboard layout orchestration for Streamlit UI."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from app.models import OptimizationRunConfig, OptimizationRunStatus, StrategyDetailView
from ui.components.chart_panel import render_chart_panel
from ui.components.control_panel import render_control_panel
from ui.components.status_panel import render_status_panel
from ui.components.strategy_detail import render_strategy_detail
from ui.components.strategy_table import render_strategy_table
from ui.components.summary_cards import render_summary_cards
from ui.components.trade_report import render_trade_report
from ui.state import UIServiceContext


@dataclass(slots=True)
class LayoutRenderResult:
    """Rendered layout snapshot used for auto-refresh decisions."""

    status: OptimizationRunStatus | None
    active_run_id: str | None


def render_dashboard(context: UIServiceContext) -> LayoutRenderResult:
    """Render full dashboard layout and execute UI actions."""

    st.title("Strategy Optimizer Research Dashboard")
    st.caption("Dataset selection, optimization runs, strategy leaderboard, detail and trade overlay.")

    action = render_control_panel(context.catalog)
    if action.refresh_requested:
        context.catalog.refresh()
        st.session_state["ui_refresh_nonce"] = int(st.session_state["ui_refresh_nonce"]) + 1

    if action.run_requested:
        try:
            run_config = OptimizationRunConfig(
                max_generations=max(1, int(st.session_state["ui_max_generations"])),
                max_candidates=max(1, int(st.session_state["ui_max_candidates"])),
            )
            status = context.run_manager.start_run(
                symbol=st.session_state["ui_symbol"],
                timeframe=st.session_state["ui_timeframe"],
                run_config=run_config,
                background=True,
            )
            st.session_state["ui_active_run_id"] = status.run_id
            st.session_state["ui_selected_strategy_id"] = ""
            st.success(f"Run started: {status.run_id}")
        except Exception as exc:
            st.session_state["ui_error_message"] = str(exc)

    active_run_id = _resolve_active_run_id(context=context)
    status = _safe_status(context=context, run_id=active_run_id)

    if st.session_state.get("ui_error_message"):
        st.error(st.session_state["ui_error_message"])
        st.session_state["ui_error_message"] = ""

    render_status_panel(status)

    table_output = render_strategy_table(
        context.query_service,
        symbol=st.session_state["ui_symbol"],
        timeframe=st.session_state["ui_timeframe"],
        run_id=active_run_id,
    )
    render_summary_cards(table_output.rows, status)

    detail = _safe_detail(
        context=context,
        strategy_id=table_output.selected_strategy_id,
        run_id=active_run_id,
        lookback_bars=int(st.session_state["ui_recent_bars"]),
    )

    detail_tabs = st.tabs(["Strategy Detail", "Trade Report", "Chart Overlay"])
    with detail_tabs[0]:
        render_strategy_detail(detail)
    with detail_tabs[1]:
        render_trade_report(
            [] if detail is None else detail.trade_log,
            strategy_id=None if detail is None else detail.strategy_id,
        )
    with detail_tabs[2]:
        render_chart_panel(
            bars=[] if detail is None else detail.chart_bars,
            overlays=[] if detail is None else detail.chart_trades,
            symbol=st.session_state["ui_symbol"],
            timeframe=st.session_state["ui_timeframe"],
        )

    return LayoutRenderResult(status=status, active_run_id=active_run_id)


def _resolve_active_run_id(context: UIServiceContext) -> str | None:
    """Resolve active run id from session or latest matching run."""

    run_id = st.session_state.get("ui_active_run_id", "") or None
    if run_id:
        return run_id
    for run in context.run_manager.list_run_states():
        if run.status.symbol == st.session_state["ui_symbol"] and run.status.timeframe == st.session_state["ui_timeframe"]:
            st.session_state["ui_active_run_id"] = run.status.run_id
            return run.status.run_id
    return None


def _safe_status(context: UIServiceContext, run_id: str | None) -> OptimizationRunStatus | None:
    """Safely fetch run status."""

    if run_id is None:
        return None
    try:
        return context.query_service.get_run_status(run_id)
    except Exception as exc:
        st.warning(f"Status fetch failed: {exc}")
        return None


def _safe_detail(
    *,
    context: UIServiceContext,
    strategy_id: str | None,
    run_id: str | None,
    lookback_bars: int,
) -> StrategyDetailView | None:
    """Safely fetch selected strategy detail."""

    if not strategy_id:
        return None
    try:
        return context.detail_service.get_strategy_detail(
            strategy_id,
            run_id=run_id,
            lookback_bars=max(50, int(lookback_bars)),
        )
    except Exception as exc:
        st.warning(f"Strategy detail fetch failed: {exc}")
        return None
