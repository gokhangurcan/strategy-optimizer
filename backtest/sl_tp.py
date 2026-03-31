"""Stop-loss / take-profit target resolution and checks."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

from app.pandas_compat import pd
from app.utils import render_param_template
from backtest.models import BacktestSettings, IntrabarExitPriority, Position, PositionSide
from strategies.models import ExitRule, StrategyConfig


@dataclass(slots=True, frozen=True)
class ExitTargets:
    """Resolved stop-loss and take-profit targets for a new position."""

    stop_price: float | None
    take_profit_price: float | None


@dataclass(slots=True, frozen=True)
class IntrabarExitHit:
    """Represents one stop/take hit inside bar range."""

    reason: str
    exit_price: float


def resolve_exit_targets(
    *,
    frame: pd.DataFrame,
    bar_index: int,
    side: PositionSide,
    entry_price: float,
    strategy_config: StrategyConfig,
) -> ExitTargets:
    """Resolve stop and take-profit targets from strategy rules."""

    stop_price = resolve_stop_price(
        frame=frame,
        bar_index=bar_index,
        side=side,
        entry_price=entry_price,
        stop_rule=strategy_config.stop_rule,
        strategy_params=strategy_config.params,
    )

    take_profit_price = resolve_take_profit_price(
        frame=frame,
        bar_index=bar_index,
        side=side,
        entry_price=entry_price,
        stop_price=stop_price,
        take_profit_rule=strategy_config.take_profit_rule,
        strategy_params=strategy_config.params,
    )

    return ExitTargets(stop_price=stop_price, take_profit_price=take_profit_price)


def resolve_timeout_bars(*, strategy_config: StrategyConfig, settings: BacktestSettings) -> int | None:
    """Resolve timeout bars using strategy + global settings."""

    values: list[int] = []
    for rule in (strategy_config.stop_rule, strategy_config.take_profit_rule):
        if rule.rule_type == "time_stop":
            if "bars" in rule.params:
                values.append(int(rule.params["bars"]))
            elif "timeout_bars" in rule.params:
                values.append(int(rule.params["timeout_bars"]))

    if strategy_config.backtest_settings.get("max_holding_bars") is not None:
        values.append(int(strategy_config.backtest_settings["max_holding_bars"]))
    if settings.max_holding_bars is not None:
        values.append(int(settings.max_holding_bars))
    if settings.timeout_bars is not None:
        values.append(int(settings.timeout_bars))

    cleaned = [value for value in values if value > 0]
    if not cleaned:
        return None
    return min(cleaned)


def check_intrabar_exit(
    *,
    position: Position,
    bar_high: float,
    bar_low: float,
    priority: IntrabarExitPriority,
) -> IntrabarExitHit | None:
    """Check whether stop or take-profit was hit inside current bar."""

    stop_hit = False
    tp_hit = False
    if position.stop_price is not None:
        stop_hit = bar_low <= position.stop_price if position.side == "long" else bar_high >= position.stop_price
    if position.take_profit_price is not None:
        tp_hit = bar_high >= position.take_profit_price if position.side == "long" else bar_low <= position.take_profit_price

    if not stop_hit and not tp_hit:
        return None

    if stop_hit and tp_hit:
        if priority == "stop_first":
            return IntrabarExitHit(reason="stop_loss", exit_price=float(position.stop_price))
        return IntrabarExitHit(reason="take_profit", exit_price=float(position.take_profit_price))

    if stop_hit:
        return IntrabarExitHit(reason="stop_loss", exit_price=float(position.stop_price))
    return IntrabarExitHit(reason="take_profit", exit_price=float(position.take_profit_price))


def resolve_stop_price(
    *,
    frame: pd.DataFrame,
    bar_index: int,
    side: PositionSide,
    entry_price: float,
    stop_rule: ExitRule,
    strategy_params: dict[str, Any],
) -> float | None:
    """Resolve stop-loss level for a position."""

    if stop_rule.rule_type == "fixed_pct":
        pct = _resolve_param(stop_rule.params, strategy_params, primary_key="pct", reference_key="pct_param")
        if pct is None:
            return None
        return _price_with_pct(entry_price=entry_price, side=side, pct=pct, is_stop=True)

    if stop_rule.rule_type == "atr_multiple":
        atr_feature = _resolve_feature_reference(
            str(stop_rule.params.get("atr_feature", "atr_14")),
            strategy_params=strategy_params,
        )
        atr_value = _read_value(frame=frame, bar_index=bar_index, column=atr_feature)
        if atr_value is None:
            return None
        mult = _resolve_param(stop_rule.params, strategy_params, primary_key="multiplier", reference_key="multiplier_param")
        mult = 1.0 if mult is None else mult
        distance = atr_value * mult
        if distance <= 0:
            return None
        return entry_price - distance if side == "long" else entry_price + distance

    if stop_rule.rule_type == "swing_level":
        ref_column = _resolve_feature_reference(
            str(stop_rule.params.get("reference", "")),
            strategy_params=strategy_params,
        )
        if not ref_column:
            return None
        ref = _read_value(frame=frame, bar_index=bar_index, column=ref_column)
        if ref is None:
            for alias in _swing_reference_aliases(ref_column):
                ref = _read_value(frame=frame, bar_index=bar_index, column=alias)
                if ref is not None:
                    break
        if ref is None:
            return None
        buffer_pct = float(stop_rule.params.get("buffer_pct", 0.0))
        if side == "long":
            return ref * (1.0 - buffer_pct)
        return ref * (1.0 + buffer_pct)

    return None


def resolve_take_profit_price(
    *,
    frame: pd.DataFrame,
    bar_index: int,
    side: PositionSide,
    entry_price: float,
    stop_price: float | None,
    take_profit_rule: ExitRule,
    strategy_params: dict[str, Any],
) -> float | None:
    """Resolve take-profit level for a position."""

    if take_profit_rule.rule_type == "fixed_pct":
        pct = _resolve_param(take_profit_rule.params, strategy_params, primary_key="pct", reference_key="pct_param")
        if pct is None:
            return None
        return _price_with_pct(entry_price=entry_price, side=side, pct=pct, is_stop=False)

    if take_profit_rule.rule_type == "atr_multiple":
        atr_feature = _resolve_feature_reference(
            str(take_profit_rule.params.get("atr_feature", "atr_14")),
            strategy_params=strategy_params,
        )
        atr_value = _read_value(frame=frame, bar_index=bar_index, column=atr_feature)
        if atr_value is None:
            return None
        mult = _resolve_param(
            take_profit_rule.params,
            strategy_params,
            primary_key="multiplier",
            reference_key="multiplier_param",
        )
        mult = 1.0 if mult is None else mult
        distance = atr_value * mult
        if distance <= 0:
            return None
        return entry_price + distance if side == "long" else entry_price - distance

    if take_profit_rule.rule_type == "risk_reward":
        if stop_price is None:
            return None
        risk_distance = abs(entry_price - stop_price)
        if risk_distance <= 0:
            return None
        rr = _resolve_param(take_profit_rule.params, strategy_params, primary_key="rr", reference_key="rr_param")
        rr = 1.0 if rr is None else rr
        distance = rr * risk_distance
        return entry_price + distance if side == "long" else entry_price - distance

    if take_profit_rule.rule_type == "signal":
        target_feature = _resolve_feature_reference(
            str(take_profit_rule.params.get("target_feature", "")),
            strategy_params=strategy_params,
        )
        if not target_feature:
            return None
        target = _read_value(frame=frame, bar_index=bar_index, column=target_feature)
        if target is None:
            return None
        factor = _resolve_param(
            take_profit_rule.params,
            strategy_params,
            primary_key="factor",
            reference_key="factor_param",
        )
        factor = 1.0 if factor is None else factor
        return float(target) * factor

    return None


def _resolve_param(
    rule_params: dict[str, Any],
    strategy_params: dict[str, Any],
    *,
    primary_key: str,
    reference_key: str,
) -> float | None:
    """Resolve numeric parameter from direct value or config param reference."""

    if primary_key in rule_params:
        value = float(rule_params[primary_key])
        return value if isfinite(value) else None

    ref = rule_params.get(reference_key)
    if ref is None:
        return None
    value = strategy_params.get(str(ref))
    if value is None:
        return None
    casted = float(value)
    return casted if isfinite(casted) else None


def _resolve_feature_reference(raw: str, *, strategy_params: dict[str, Any]) -> str:
    """Resolve optional parameter placeholders in feature-name references."""

    token = str(raw).strip()
    if not token:
        return ""
    return render_param_template(token, strategy_params)


def _read_value(frame: pd.DataFrame, *, bar_index: int, column: str) -> float | None:
    """Read one numeric column value from bar index when available."""

    if column not in frame.columns:
        return None
    value = frame.iloc[bar_index][column]
    if pd.isna(value):
        return None
    casted = float(value)
    if not isfinite(casted):
        return None
    return casted


def _price_with_pct(*, entry_price: float, side: PositionSide, pct: float, is_stop: bool) -> float:
    """Convert percentage distance into absolute target price."""

    if pct <= 0:
        return entry_price
    if side == "long":
        return entry_price * (1.0 - pct if is_stop else 1.0 + pct)
    return entry_price * (1.0 + pct if is_stop else 1.0 - pct)


def _swing_reference_aliases(reference: str) -> tuple[str, ...]:
    """Return known feature aliases for swing-level stop references."""

    lookup = {
        "last_swing_low": ("swing_low_level_ps3", "structure_ref_low_ps3"),
        "last_swing_high": ("swing_high_level_ps3", "structure_ref_high_ps3"),
    }
    return lookup.get(reference, ())
