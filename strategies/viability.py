"""Strategy binding and signal-viability diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.pandas_compat import pd
from app.utils import render_param_template
from backtest.executor import evaluate_ruleset, evaluate_strategy_signals
from strategies.models import RuleCondition, StrategyConfig


@dataclass(slots=True)
class SignalViabilityStats:
    """Counts used for fast viability diagnostics on one execution frame."""

    bars: int = 0
    direction_true: int = 0
    entry_true: int = 0
    filter_true: int = 0
    base_entry_true: int = 0
    long_entry_true: int = 0
    short_entry_true: int = 0


@dataclass(slots=True)
class StrategyViabilityReport:
    """Structured viability audit result for one strategy config."""

    strategy_id: str
    is_viable: bool
    reason_codes: list[str] = field(default_factory=list)
    missing_columns: list[str] = field(default_factory=list)
    required_columns: list[str] = field(default_factory=list)
    referenced_params: list[str] = field(default_factory=list)
    stats: SignalViabilityStats = field(default_factory=SignalViabilityStats)


def assess_strategy_viability(
    *,
    strategy_config: StrategyConfig,
    frame: pd.DataFrame,
    min_base_entries: int = 1,
    min_rows: int = 60,
) -> StrategyViabilityReport:
    """Run binding + signal viability checks for one strategy over one frame."""

    missing, required, referenced_params = _binding_issues(strategy_config=strategy_config, frame=frame)
    reasons: list[str] = []
    stats = SignalViabilityStats(bars=len(frame))

    if len(frame) < min_rows:
        reasons.append("segment_too_short")
    if missing:
        reasons.append("invalid_feature_binding")
    if _is_warmup_exhausted(frame=frame, required_columns=required):
        reasons.append("warmup_exhausted")

    if "invalid_feature_binding" not in reasons and len(frame) > 0:
        stats = _signal_stats(strategy_config=strategy_config, frame=frame)
        if stats.base_entry_true < min_base_entries:
            if stats.direction_true > 0 and stats.entry_true > 0:
                reasons.append("overfiltered")
            else:
                reasons.append("no_entry_signal")
            if _no_price_action_events(frame=frame, strategy_config=strategy_config):
                reasons.append("no_pa_events")
        if stats.base_entry_true > 0 and (stats.long_entry_true + stats.short_entry_true) == 0:
            reasons.append("execution_guard_rejected")

    reason_codes = _dedupe_keep_order(reasons)
    return StrategyViabilityReport(
        strategy_id=strategy_config.id,
        is_viable=len(reason_codes) == 0,
        reason_codes=reason_codes,
        missing_columns=missing,
        required_columns=required,
        referenced_params=referenced_params,
        stats=stats,
    )


def _binding_issues(*, strategy_config: StrategyConfig, frame: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Collect missing columns and referenced params from strategy rules."""

    required_columns: set[str] = set()
    missing_columns: set[str] = set()
    referenced_params: set[str] = set()
    frame_columns = set(frame.columns)
    params = strategy_config.params

    def resolve_operand(operand: Any) -> None:
        if not isinstance(operand, str):
            return
        token = operand.strip()
        if not token:
            return
        rendered = render_param_template(token, params)
        if rendered in frame_columns:
            required_columns.add(rendered)
            return
        if rendered in params:
            referenced_params.add(rendered)
            return
        if token in frame_columns:
            required_columns.add(token)
            return
        if token in params:
            referenced_params.add(token)
            return
        if _is_numeric_literal(token):
            return
        missing_columns.add(token)

    for ruleset in (
        strategy_config.direction_rules,
        strategy_config.entry_rules,
        strategy_config.filter_rules,
    ):
        for condition in ruleset.conditions:
            _collect_condition_operands(condition=condition, resolve_operand=resolve_operand)

    _collect_exit_dependencies(
        strategy_config=strategy_config,
        frame_columns=frame_columns,
        required_columns=required_columns,
        missing_columns=missing_columns,
        referenced_params=referenced_params,
    )
    return sorted(missing_columns), sorted(required_columns), sorted(referenced_params)


def _collect_condition_operands(*, condition: RuleCondition, resolve_operand: Any) -> None:
    """Collect rule operands used by a single condition."""

    resolve_operand(condition.left)
    if condition.operator in {"in", "not_in"}:
        return
    resolve_operand(condition.right)


def _collect_exit_dependencies(
    *,
    strategy_config: StrategyConfig,
    frame_columns: set[str],
    required_columns: set[str],
    missing_columns: set[str],
    referenced_params: set[str],
) -> None:
    """Collect feature/param dependencies from exit rule definitions."""

    for rule in (strategy_config.stop_rule, strategy_config.take_profit_rule):
        params = rule.params
        param_ref_keys = ("pct_param", "multiplier_param", "rr_param", "factor_param")
        for key in param_ref_keys:
            value = params.get(key)
            if isinstance(value, str) and value:
                if value in strategy_config.params:
                    referenced_params.add(value)
                else:
                    missing_columns.add(value)

        if rule.rule_type == "atr_multiple":
            feature = render_param_template(str(params.get("atr_feature", "")).strip(), strategy_config.params)
            if feature:
                if feature in frame_columns:
                    required_columns.add(feature)
                else:
                    missing_columns.add(feature)
        elif rule.rule_type == "signal":
            feature = render_param_template(str(params.get("target_feature", "")).strip(), strategy_config.params)
            if feature:
                if feature in frame_columns:
                    required_columns.add(feature)
                else:
                    missing_columns.add(feature)
        elif rule.rule_type == "swing_level":
            reference = render_param_template(str(params.get("reference", "")).strip(), strategy_config.params)
            if not reference:
                continue
            if reference in frame_columns:
                required_columns.add(reference)
                continue
            alias_candidates = _swing_reference_aliases(reference)
            for alias in alias_candidates:
                if alias in frame_columns:
                    required_columns.add(alias)
                    break
            else:
                missing_columns.add(reference)

    for key in ("long_entry_column", "short_entry_column", "long_exit_column", "short_exit_column", "direction_column"):
        value = strategy_config.backtest_settings.get(key)
        if not isinstance(value, str):
            continue
        token = render_param_template(value.strip(), strategy_config.params)
        if not token:
            continue
        if token in frame_columns:
            required_columns.add(token)
        else:
            missing_columns.add(token)


def _swing_reference_aliases(reference: str) -> tuple[str, ...]:
    """Return known column aliases for swing-level stop references."""

    lookup = {
        "last_swing_low": ("swing_low_level_ps3", "structure_ref_low_ps3"),
        "last_swing_high": ("swing_high_level_ps3", "structure_ref_high_ps3"),
    }
    return lookup.get(reference, ())


def _signal_stats(*, strategy_config: StrategyConfig, frame: pd.DataFrame) -> SignalViabilityStats:
    """Compute deterministic signal counters over a frame."""

    allow_long = bool(strategy_config.backtest_settings.get("allow_long", True))
    allow_short = bool(strategy_config.backtest_settings.get("allow_short", True))
    stats = SignalViabilityStats(bars=len(frame))

    for bar_index in range(len(frame)):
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
        signals = evaluate_strategy_signals(
            frame=frame,
            bar_index=bar_index,
            strategy_config=strategy_config,
            allow_long=allow_long,
            allow_short=allow_short,
        )

        stats.direction_true += int(direction_ok)
        stats.entry_true += int(entry_ok)
        stats.filter_true += int(filter_ok)
        stats.base_entry_true += int(base_entry_ok)
        stats.long_entry_true += int(signals.long_entry)
        stats.short_entry_true += int(signals.short_entry)
    return stats


def _is_warmup_exhausted(*, frame: pd.DataFrame, required_columns: list[str]) -> bool:
    """Return true when required columns exist but remain fully NaN."""

    if not required_columns:
        return False
    for column in required_columns:
        if column not in frame.columns:
            continue
        series = frame[column]
        if not series.isna().all():
            return False
    return True


def _no_price_action_events(*, frame: pd.DataFrame, strategy_config: StrategyConfig) -> bool:
    """Check whether referenced price-action event columns are all inactive."""

    pa_tokens = ("swing", "bos_", "choch_", "liq_", "fvg_", "structure_bias", "hh_", "hl_", "lh_", "ll_")
    columns: set[str] = set()
    for ruleset in (
        strategy_config.direction_rules,
        strategy_config.entry_rules,
        strategy_config.filter_rules,
    ):
        for condition in ruleset.conditions:
            for operand in (condition.left, condition.right):
                if not isinstance(operand, str):
                    continue
                token = render_param_template(operand.strip(), strategy_config.params)
                if token not in frame.columns:
                    continue
                if any(part in token for part in pa_tokens):
                    columns.add(token)
    if not columns:
        return False

    for column in sorted(columns):
        series = frame[column]
        non_na = series.dropna()
        if len(non_na) == 0:
            continue
        if (non_na.astype(float) > 0.0).any():
            return False
    return True


def _is_numeric_literal(value: str) -> bool:
    """Return true when string can be parsed as numeric literal."""

    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _dedupe_keep_order(values: list[str]) -> list[str]:
    """Deduplicate reason codes while preserving insertion order."""

    out: list[str] = []
    seen: set[str] = set()
    for item in values:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out
