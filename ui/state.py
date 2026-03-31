"""Streamlit session-state and service wiring helpers."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from app.data_catalog import DataCatalogService
from app.result_queries import ResultQueryService
from app.run_manager import OptimizationRunManager
from app.strategy_detail_service import StrategyDetailService


@dataclass(slots=True)
class UIServiceContext:
    """UI-facing service bundle reused across reruns."""

    catalog: DataCatalogService
    run_manager: OptimizationRunManager
    query_service: ResultQueryService
    detail_service: StrategyDetailService
    config_path: str
    override_path: str | None


def initialize_page() -> None:
    """Set Streamlit page defaults."""

    st.set_page_config(
        page_title="Strategy Optimizer Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def initialize_session_state() -> None:
    """Initialize UI session keys with deterministic defaults."""

    defaults = {
        "ui_config_path": "configs/base.yaml",
        "ui_override_path": "",
        "ui_symbol": "",
        "ui_timeframe": "",
        "ui_active_run_id": "",
        "ui_selected_strategy_id": "",
        "ui_max_generations": 1,
        "ui_max_candidates": 50,
        "ui_recent_bars": 500,
        "ui_auto_refresh": True,
        "ui_refresh_interval_seconds": 3,
        "ui_search_text": "",
        "ui_sort_by": "final_score",
        "ui_sort_ascending": False,
        "ui_limit": 200,
        "ui_family_filter": [],
        "ui_refresh_nonce": 0,
        "ui_error_message": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_service_context(*, config_path: str, override_path: str | None) -> UIServiceContext:
    """Build or reuse service context bound to config signature."""

    signature = (config_path, override_path)
    cached_signature = st.session_state.get("_ui_service_signature")
    cached_context = st.session_state.get("_ui_service_context")
    if cached_context is not None and cached_signature == signature:
        return cached_context

    catalog = DataCatalogService(root_dir="data")
    catalog.refresh()
    run_manager = OptimizationRunManager(
        base_config_path=config_path,
        override_config_path=override_path,
        data_catalog=catalog,
        default_background=True,
    )
    query_service = ResultQueryService(run_manager=run_manager)
    detail_service = StrategyDetailService(run_manager=run_manager)

    context = UIServiceContext(
        catalog=catalog,
        run_manager=run_manager,
        query_service=query_service,
        detail_service=detail_service,
        config_path=config_path,
        override_path=override_path,
    )
    st.session_state["_ui_service_signature"] = signature
    st.session_state["_ui_service_context"] = context
    return context
