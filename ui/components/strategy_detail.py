"""Selected strategy detail component."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.models import StrategyDetailView
from ui.formatters import dict_to_records, format_float

_INDICATOR_PREFIXES = ("ema_", "sma_", "wma_", "rsi_", "macd_", "atr_", "bb_", "donchian_", "stoch_", "cci_")
_PRICE_ACTION_PREFIXES = ("swing_", "hh_", "hl_", "lh_", "ll_", "bos_", "choch_", "liquidity_", "fvg_", "structure_", "bias_")


def render_strategy_detail(detail: StrategyDetailView | None) -> None:
    """Render selected strategy details."""

    st.subheader("Selected Strategy Detail")
    if detail is None:
        st.info("Select a strategy row to see detail.")
        return

    top_cols = st.columns(6)
    top_cols[0].metric("Strategy ID", detail.strategy_id)
    top_cols[1].metric("Family", detail.family)
    top_cols[2].metric("Template", detail.template_name)
    top_cols[3].metric("Generation", str(detail.generation))
    top_cols[4].metric("Final Score", format_float(detail.final_score, precision=6))
    top_cols[5].metric("Status", detail.status)

    indicator_features, price_action_features = _extract_feature_groups(detail.rules)
    feature_cols = st.columns(2)
    with feature_cols[0]:
        st.markdown("**Indicator Features**")
        if indicator_features:
            st.write(", ".join(indicator_features))
        else:
            st.write("-")
    with feature_cols[1]:
        st.markdown("**Price Action Features**")
        if price_action_features:
            st.write(", ".join(price_action_features))
        else:
            st.write("-")

    section_tabs = st.tabs(["Params", "Rules", "Scoring", "Metrics", "Lineage"])
    with section_tabs[0]:
        _render_mapping(detail.params, empty_message="No params.")
    with section_tabs[1]:
        _render_rules(detail.rules)
    with section_tabs[2]:
        _render_mapping(detail.scoring_breakdown, empty_message="No scoring breakdown.")
    with section_tabs[3]:
        _render_mapping(detail.evaluation_metrics, empty_message="No evaluation metrics.")
    with section_tabs[4]:
        if detail.lineage:
            st.write(" -> ".join(detail.lineage))
        else:
            st.write("-")

    with st.expander("Stop / Take Profit", expanded=False):
        stop_rule = detail.rules.get("stop_rule", {})
        take_profit_rule = detail.rules.get("take_profit_rule", {})
        st.markdown("**Stop Rule**")
        st.write(_rule_summary(stop_rule))
        st.markdown("**Take Profit Rule**")
        st.write(_rule_summary(take_profit_rule))


def _render_mapping(payload: dict[str, Any], *, empty_message: str) -> None:
    """Render key-value mapping as readable table."""

    if not payload:
        st.info(empty_message)
        return
    st.dataframe(dict_to_records(payload), use_container_width=True, hide_index=True)


def _render_rules(rules: dict[str, Any]) -> None:
    """Render rule sets in readable block format."""

    if not rules:
        st.info("No rules.")
        return
    for name in ("direction_rules", "entry_rules", "filter_rules"):
        payload = rules.get(name, {})
        st.markdown(f"**{name}**")
        st.write(_rule_summary(payload))


def _rule_summary(payload: Any) -> str:
    """Build human-readable summary from rule payload."""

    if not isinstance(payload, dict):
        return str(payload)
    logic = str(payload.get("logic", "all")).upper()
    conditions = payload.get("conditions", [])
    if not isinstance(conditions, list) or not conditions:
        if payload.get("rule_type"):
            return f"type={payload.get('rule_type')} params={payload.get('params', {})}"
        return "-"

    parts: list[str] = []
    for cond in conditions:
        if not isinstance(cond, dict):
            parts.append(str(cond))
            continue
        left = cond.get("left", "")
        operator = cond.get("operator", "")
        right = cond.get("right", "")
        parts.append(f"{left} {operator} {right}")
    return f"{logic}: " + " | ".join(parts)


def _extract_feature_groups(rules: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Extract feature tokens from rule conditions and split by type."""

    tokens: set[str] = set()
    for key in ("direction_rules", "entry_rules", "filter_rules"):
        payload = rules.get(key, {})
        conditions = payload.get("conditions", []) if isinstance(payload, dict) else []
        if not isinstance(conditions, list):
            continue
        for item in conditions:
            if not isinstance(item, dict):
                continue
            left = str(item.get("left", "")).strip()
            if left:
                tokens.add(left)

    indicators = sorted([token for token in tokens if token.lower().startswith(_INDICATOR_PREFIXES)])
    price_action = sorted([token for token in tokens if token.lower().startswith(_PRICE_ACTION_PREFIXES)])
    return indicators, price_action
