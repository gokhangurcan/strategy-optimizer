"""Strategy signature helpers for exact/semantic candidate identity."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from app.utils import fingerprint_payload, render_param_template
from strategies.models.rule_models import RuleCondition, RuleSet
from strategies.models.strategy_config import StrategyConfig


def stable_strategy_payload(config: StrategyConfig) -> dict[str, Any]:
    """Return deterministic payload used for exact strategy identity."""

    return {
        "family": config.family,
        "template_name": config.template_name,
        "components": list(config.components),
        "params": _normalize(config.params),
        "direction_rules": _normalize(asdict(config.direction_rules)),
        "entry_rules": _normalize(asdict(config.entry_rules)),
        "filter_rules": _normalize(asdict(config.filter_rules)),
        "stop_rule": _normalize(asdict(config.stop_rule)),
        "take_profit_rule": _normalize(asdict(config.take_profit_rule)),
        "backtest_settings": _normalize(config.backtest_settings),
    }


def exact_strategy_signature(config: StrategyConfig) -> str:
    """Return exact configuration signature independent of runtime-only fields."""

    return fingerprint_payload(stable_strategy_payload(config))


def semantic_strategy_signature(config: StrategyConfig) -> str:
    """Return coarse semantic signature for near-duplicate grouping."""

    payload = {
        "family": config.family,
        "template_name": config.template_name,
        "params_bucketed": {
            str(key): _bucket_value(value)
            for key, value in sorted(config.params.items(), key=lambda item: item[0])
        },
        "rule_skeleton": {
            "direction": _ruleset_skeleton(config.direction_rules, config.params),
            "entry": _ruleset_skeleton(config.entry_rules, config.params),
            "filter": _ruleset_skeleton(config.filter_rules, config.params),
        },
        "rule_counts": {
            "direction": len(config.direction_rules.conditions),
            "entry": len(config.entry_rules.conditions),
            "filter": len(config.filter_rules.conditions),
        },
        "logic_shape": {
            "direction": config.direction_rules.logic,
            "entry": config.entry_rules.logic,
            "filter": config.filter_rules.logic,
        },
        "exit_shape": {
            "stop_type": config.stop_rule.rule_type,
            "take_profit_type": config.take_profit_rule.rule_type,
        },
        "backtest_shape": _mapping_shape(config.backtest_settings),
    }
    return fingerprint_payload(payload)


def rule_structure_signature(config: StrategyConfig) -> str:
    """Return signature focused only on strategy rule structure."""

    payload = {
        "family": config.family,
        "template_name": config.template_name,
        "direction": _ruleset_skeleton(config.direction_rules, config.params),
        "entry": _ruleset_skeleton(config.entry_rules, config.params),
        "filter": _ruleset_skeleton(config.filter_rules, config.params),
        "stop_type": config.stop_rule.rule_type,
        "take_profit_type": config.take_profit_rule.rule_type,
    }
    return fingerprint_payload(payload)


def _ruleset_skeleton(ruleset: RuleSet, params: dict[str, Any]) -> dict[str, Any]:
    """Build compact and stable skeleton for one ruleset."""

    conditions: list[dict[str, Any]] = []
    operator_counts: dict[str, int] = {}
    for condition in ruleset.conditions:
        left = _operand_token(condition.left, params)
        right = _operand_token(condition.right, params)
        operator = str(condition.operator)
        operator_counts[operator] = operator_counts.get(operator, 0) + 1
        conditions.append(
            {
                "left": left,
                "operator": operator,
                "right": right,
                "lookback": int(condition.lookback),
                "negate": bool(condition.negate),
            }
        )
    conditions.sort(
        key=lambda item: (
            item["left"],
            item["operator"],
            item["right"],
            item["lookback"],
            item["negate"],
        )
    )
    return {
        "logic": ruleset.logic,
        "condition_count": len(ruleset.conditions),
        "operator_counts": dict(sorted(operator_counts.items(), key=lambda item: item[0])),
        "conditions": conditions,
    }


def _operand_token(value: Any, params: dict[str, Any]) -> str:
    """Return stable operand token used in semantic rule skeleton."""

    if isinstance(value, str):
        rendered = render_param_template(value.strip(), params)
        if _is_numeric_literal(rendered):
            return f"num:{_numeric_bucket(float(rendered))}"
        if rendered:
            return f"col:{rendered}"
        return "str:empty"
    if isinstance(value, bool):
        return "bool:1" if value else "bool:0"
    if isinstance(value, (int, float)):
        return f"num:{_numeric_bucket(float(value))}"
    if isinstance(value, list):
        tokens = sorted(_operand_token(item, params) for item in value)
        return f"list:{'|'.join(tokens)}"
    if isinstance(value, tuple):
        tokens = sorted(_operand_token(item, params) for item in value)
        return f"tuple:{'|'.join(tokens)}"
    return f"type:{type(value).__name__.lower()}"


def _mapping_shape(value: dict[str, Any]) -> dict[str, Any]:
    """Return bucketed deterministic shape for dict-like settings."""

    return {
        str(key): _bucket_value(item)
        for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
    }


def _bucket_value(value: Any) -> Any:
    """Bucket one value for semantic grouping."""

    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, float)):
        return _numeric_bucket(float(value))
    if isinstance(value, str):
        rendered = value.strip()
        if _is_numeric_literal(rendered):
            return _numeric_bucket(float(rendered))
        return rendered.lower()
    if isinstance(value, dict):
        return {
            str(key): _bucket_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, list):
        return [_bucket_value(item) for item in value]
    if isinstance(value, tuple):
        return [_bucket_value(item) for item in value]
    return str(value)


def _numeric_bucket(value: float) -> float:
    """Bucket numeric values into coarse deterministic bins."""

    abs_value = abs(value)
    if abs_value >= 1000.0:
        return round(value, -2)
    if abs_value >= 100.0:
        return round(value, -1)
    if abs_value >= 10.0:
        return round(value, 0)
    if abs_value >= 1.0:
        return round(value, 1)
    if abs_value >= 0.1:
        return round(value, 2)
    if abs_value >= 0.01:
        return round(value, 3)
    return round(value, 5)


def _normalize(value: Any) -> Any:
    """Normalize payload recursively so hashes are deterministic."""

    if isinstance(value, dict):
        return {
            str(key): _normalize(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, tuple):
        return [_normalize(item) for item in value]
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    return value


def _is_numeric_literal(value: str) -> bool:
    """Return true when value can be parsed as a float literal."""

    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False

