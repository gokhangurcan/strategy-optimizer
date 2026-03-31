"""Rule execution helpers for deterministic signal evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.pandas_compat import pd
from app.utils import render_param_template
from strategies.models import RuleCondition, RuleSet, StrategyConfig


@dataclass(slots=True, frozen=True)
class StrategyBarSignals:
    """Resolved side-specific entry/exit signals for one bar."""

    long_entry: bool = False
    short_entry: bool = False
    long_exit: bool = False
    short_exit: bool = False
    direction_ok: bool = False
    entry_ok: bool = False
    filter_ok: bool = False


def evaluate_strategy_signals(
    *,
    frame: pd.DataFrame,
    bar_index: int,
    strategy_config: StrategyConfig,
    allow_long: bool,
    allow_short: bool,
) -> StrategyBarSignals:
    """Evaluate strategy rules and return side-specific signals."""

    direction_ok = evaluate_ruleset(
        frame=frame,
        bar_index=bar_index,
        ruleset=strategy_config.direction_rules,
        strategy_params=strategy_config.params,
    )
    entry_ok = evaluate_ruleset(
        frame=frame,
        bar_index=bar_index,
        ruleset=strategy_config.entry_rules,
        strategy_params=strategy_config.params,
    )
    filter_ok = evaluate_ruleset(
        frame=frame,
        bar_index=bar_index,
        ruleset=strategy_config.filter_rules,
        empty_ruleset_default=True,
        strategy_params=strategy_config.params,
    )

    base_entry_ok = direction_ok and entry_ok and filter_ok
    settings = strategy_config.backtest_settings

    long_entry_column = _as_optional_str(settings.get("long_entry_column"))
    short_entry_column = _as_optional_str(settings.get("short_entry_column"))
    if long_entry_column is not None or short_entry_column is not None:
        long_entry = allow_long and filter_ok and _read_truthy(frame, bar_index, long_entry_column)
        short_entry = allow_short and filter_ok and _read_truthy(frame, bar_index, short_entry_column)
    else:
        long_entry, short_entry = infer_entry_sides(
            frame=frame,
            bar_index=bar_index,
            base_entry_ok=base_entry_ok,
            allow_long=allow_long,
            allow_short=allow_short,
            settings=settings,
        )

    long_exit_column = _as_optional_str(settings.get("long_exit_column"))
    short_exit_column = _as_optional_str(settings.get("short_exit_column"))
    long_exit = _read_truthy(frame, bar_index, long_exit_column)
    short_exit = _read_truthy(frame, bar_index, short_exit_column)

    return StrategyBarSignals(
        long_entry=long_entry,
        short_entry=short_entry,
        long_exit=long_exit,
        short_exit=short_exit,
        direction_ok=direction_ok,
        entry_ok=entry_ok,
        filter_ok=filter_ok,
    )


def evaluate_ruleset(
    *,
    frame: pd.DataFrame,
    bar_index: int,
    ruleset: RuleSet,
    empty_ruleset_default: bool = False,
    strategy_params: dict[str, Any] | None = None,
) -> bool:
    """Evaluate one rule set on bar index using only current/past bars."""

    if len(ruleset.conditions) == 0:
        return bool(empty_ruleset_default)

    decisions = [
        evaluate_condition(
            frame=frame,
            bar_index=bar_index,
            condition=condition,
            strategy_params=strategy_params,
        )
        for condition in ruleset.conditions
    ]
    if ruleset.logic == "all":
        return all(decisions)
    return any(decisions)


def evaluate_condition(
    *,
    frame: pd.DataFrame,
    bar_index: int,
    condition: RuleCondition,
    strategy_params: dict[str, Any] | None = None,
) -> bool:
    """Evaluate one condition against dataframe row history."""

    current_index = bar_index - condition.lookback
    if current_index < 0:
        return False

    left_value = _resolve_operand(
        frame=frame,
        bar_index=current_index,
        operand=condition.left,
        strategy_params=strategy_params,
    )
    if left_value is None:
        return False

    operator = condition.operator
    if operator in {"cross_above", "cross_below"}:
        previous_index = current_index - 1
        if previous_index < 0:
            return False
        left_prev = _resolve_operand(
            frame=frame,
            bar_index=previous_index,
            operand=condition.left,
            strategy_params=strategy_params,
        )
        right_now = _resolve_operand(
            frame=frame,
            bar_index=current_index,
            operand=condition.right,
            strategy_params=strategy_params,
        )
        right_prev = _resolve_operand(
            frame=frame,
            bar_index=previous_index,
            operand=condition.right,
            strategy_params=strategy_params,
        )
        if left_prev is None or right_now is None or right_prev is None:
            return False
        try:
            if operator == "cross_above":
                decision = (left_prev <= right_prev) and (left_value > right_now)
            else:
                decision = (left_prev >= right_prev) and (left_value < right_now)
        except (TypeError, ValueError):
            return False
        return not decision if condition.negate else decision

    right_value = _resolve_operand(
        frame=frame,
        bar_index=current_index,
        operand=condition.right,
        strategy_params=strategy_params,
    )
    if right_value is None and operator not in {"in", "not_in"}:
        return False

    decision = _apply_operator(left=left_value, right=right_value, operator=operator)
    return not decision if condition.negate else decision


def infer_entry_sides(
    *,
    frame: pd.DataFrame,
    bar_index: int,
    base_entry_ok: bool,
    allow_long: bool,
    allow_short: bool,
    settings: dict[str, Any],
) -> tuple[bool, bool]:
    """Infer long/short entries when explicit side columns are not provided."""

    if not base_entry_ok:
        return False, False

    if allow_long and not allow_short:
        return True, False
    if allow_short and not allow_long:
        return False, True
    if not allow_long and not allow_short:
        return False, False

    bias_column = _as_optional_str(settings.get("direction_column"))
    if bias_column is None:
        for candidate in ("structure_bias_close_ps3", "structure_bias", "market_bias"):
            if candidate in frame.columns:
                bias_column = candidate
                break

    if bias_column is None:
        return True, True

    bias_value = _resolve_operand(frame=frame, bar_index=bar_index, operand=bias_column)
    if bias_value is None:
        return False, False

    if float(bias_value) > 0:
        return True, False
    if float(bias_value) < 0:
        return False, True
    return False, False


def _resolve_operand(
    *,
    frame: pd.DataFrame,
    bar_index: int,
    operand: Any,
    strategy_params: dict[str, Any] | None = None,
) -> Any:
    """Resolve operand value from scalar literal or dataframe column name."""

    if isinstance(operand, str):
        text = operand.strip()
        rendered = render_param_template(text, strategy_params)
        if rendered in frame.columns:
            value = frame.iloc[bar_index][rendered]
            if pd.isna(value):
                return None
            return value
        if strategy_params is not None and rendered in strategy_params:
            value = strategy_params[rendered]
            try:
                if pd.isna(value):
                    return None
            except Exception:
                pass
            return value
        if text in frame.columns:
            value = frame.iloc[bar_index][text]
            if pd.isna(value):
                return None
            return value
        if strategy_params is not None and text in strategy_params:
            value = strategy_params[text]
            try:
                if pd.isna(value):
                    return None
            except Exception:
                pass
            return value
        try:
            return float(text)
        except (TypeError, ValueError):
            return rendered
    return operand


def _apply_operator(*, left: Any, right: Any, operator: str) -> bool:
    """Apply rule operator."""

    try:
        if operator == "gt":
            return float(left) > float(right)
        if operator == "gte":
            return float(left) >= float(right)
        if operator == "lt":
            return float(left) < float(right)
        if operator == "lte":
            return float(left) <= float(right)
        if operator == "eq":
            return left == right
        if operator == "neq":
            return left != right
        if operator == "in":
            if isinstance(right, (list, tuple, set)):
                return left in right
            return left == right
        if operator == "not_in":
            if isinstance(right, (list, tuple, set)):
                return left not in right
            return left != right
    except (TypeError, ValueError):
        return False
    raise ValueError(f"Unsupported rule operator: {operator!r}")


def _read_truthy(frame: pd.DataFrame, bar_index: int, column: str | None) -> bool:
    """Read column value as boolean event signal."""

    if column is None or column not in frame.columns:
        return False
    value = frame.iloc[bar_index][column]
    if pd.isna(value):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value) > 0
    if isinstance(value, str):
        return value.lower().strip() in {"1", "true", "yes", "long", "short", "buy", "sell"}
    return bool(value)


def _as_optional_str(value: Any) -> str | None:
    """Normalize optional config value into string."""

    if value is None:
        return None
    text = str(value).strip()
    return text if text else None
