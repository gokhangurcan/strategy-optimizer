"""Best strategies table component with sorting/filtering and selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st

from app.models import StrategyTableRow
from app.result_queries import ResultQueryService
from ui.formatters import strategy_rows_to_dataframe

TABLE_COLUMNS = [
    "rank",
    "strategy_id",
    "family",
    "template_name",
    "symbol",
    "timeframe",
    "generation",
    "total_trades",
    "win_rate",
    "net_profit",
    "total_return",
    "profit_factor",
    "expectancy",
    "avg_trade",
    "max_drawdown",
    "recovery_factor",
    "consistency_score",
    "robustness_score",
    "final_score",
    "regime_fit_score",
    "last_updated",
]


@dataclass(slots=True)
class StrategyTableOutput:
    """Output payload from strategy table render."""

    rows: list[StrategyTableRow]
    selected_strategy_id: str | None


def render_strategy_table(
    query_service: ResultQueryService,
    *,
    symbol: str,
    timeframe: str,
    run_id: str | None,
) -> StrategyTableOutput:
    """Render sortable/filterable best strategies table."""

    st.subheader("Best Strategies")

    controls = st.columns([2, 2, 1, 1, 1])
    with controls[0]:
        st.text_input("Search", key="ui_search_text", placeholder="strategy_id/family/template")
    with controls[1]:
        st.multiselect("Family Filter", options=_collect_families(query_service, symbol=symbol, timeframe=timeframe), key="ui_family_filter")
    with controls[2]:
        st.selectbox("Sort By", options=TABLE_COLUMNS, key="ui_sort_by")
    with controls[3]:
        st.checkbox("Ascending", key="ui_sort_ascending")
    with controls[4]:
        st.number_input("Row Limit", min_value=10, max_value=5000, step=10, key="ui_limit")

    filters: dict[str, Any] = {}
    if st.session_state.get("ui_family_filter"):
        filters["family"] = list(st.session_state["ui_family_filter"])

    rows = query_service.get_best_strategies(
        symbol=symbol,
        timeframe=timeframe,
        run_id=run_id,
        sort_by=st.session_state["ui_sort_by"],
        ascending=bool(st.session_state["ui_sort_ascending"]),
        limit=int(st.session_state["ui_limit"]),
        filters=filters,
        search=st.session_state["ui_search_text"],
    )
    if not rows:
        st.info("No strategy results yet. Run optimization and refresh.")
        st.session_state["ui_selected_strategy_id"] = ""
        return StrategyTableOutput(rows=[], selected_strategy_id=None)

    df = strategy_rows_to_dataframe(rows)
    selected_id = _render_selectable_dataframe(df=df, rows=rows)
    st.caption(f"Rows: {len(rows)} | Selected: {selected_id or '-'}")
    return StrategyTableOutput(rows=rows, selected_strategy_id=selected_id)


def _render_selectable_dataframe(df: Any, rows: list[StrategyTableRow]) -> str | None:
    """Render table and resolve selected strategy id."""

    selected_id = st.session_state.get("ui_selected_strategy_id", "")
    try:
        event = st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="ui_strategy_table_df",
        )
        selected_rows = getattr(event, "selection", {}).get("rows", [])
        if selected_rows:
            index = int(selected_rows[0])
            selected_id = str(df.iloc[index]["strategy_id"])
            st.session_state["ui_selected_strategy_id"] = selected_id
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)

    strategy_ids = [item.strategy_id for item in rows]
    if selected_id not in strategy_ids:
        selected_id = strategy_ids[0]

    selected_id = st.selectbox(
        "Selected Strategy",
        options=strategy_ids,
        index=strategy_ids.index(selected_id),
        key="ui_selected_strategy_picker",
    )
    st.session_state["ui_selected_strategy_id"] = selected_id
    return selected_id


def _collect_families(
    query_service: ResultQueryService,
    *,
    symbol: str,
    timeframe: str,
) -> list[str]:
    """Collect family options from current dataset scope."""

    rows = query_service.get_best_strategies(
        symbol=symbol,
        timeframe=timeframe,
        limit=2000,
    )
    families = sorted({item.family for item in rows})
    return families
