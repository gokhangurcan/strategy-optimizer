"""Dynamic re-ranking for active strategy pool."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Sequence

from app.utils import parse_datetime
from adaptation.models import (
    ActivePoolRankingWeights,
    ActivePoolResult,
    ActiveStrategy,
    StrategyRankingBreakdown,
)


@dataclass(slots=True)
class ReRankingConfig:
    """Configuration for dynamic pool re-ranking."""

    max_active: int | None = None
    max_standby: int | None = None
    default_global_score: float = 0.5
    default_regime_fit: float = 0.5
    default_recent_score: float = 0.5
    default_degradation_penalty: float = 0.0
    weights: ActivePoolRankingWeights = field(default_factory=ActivePoolRankingWeights)

    def validate(self) -> None:
        """Validate re-ranking config values."""

        if self.max_active is not None and self.max_active <= 0:
            raise ValueError("ReRankingConfig.max_active must be > 0 when provided.")
        if self.max_standby is not None and self.max_standby < 0:
            raise ValueError("ReRankingConfig.max_standby must be >= 0 when provided.")
        for name, value in (
            ("default_global_score", self.default_global_score),
            ("default_regime_fit", self.default_regime_fit),
            ("default_recent_score", self.default_recent_score),
        ):
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"ReRankingConfig.{name} must be in [0, 1].")
        if self.default_degradation_penalty < 0.0:
            raise ValueError("ReRankingConfig.default_degradation_penalty must be >= 0.")
        self.weights.validate()


@dataclass(slots=True)
class PoolReRanker:
    """Re-rank active pool strategies using global/regime/recent/degradation components."""

    config: ReRankingConfig = field(default_factory=ReRankingConfig)

    def rerank(
        self,
        *,
        pool: ActivePoolResult | Sequence[ActiveStrategy],
        asof_timestamp: datetime,
        current_regime: str,
        global_scores: Mapping[str, float],
        regime_fit_scores: Mapping[str, float],
        recent_scores: Mapping[str, float] | None = None,
        degradation_scores: Mapping[str, float] | None = None,
        config: ReRankingConfig | None = None,
    ) -> ActivePoolResult:
        """Return re-ranked pool with updated statuses and active weights."""

        cfg = config or self.config
        cfg.validate()

        strategies, inferred_max_active, inferred_max_standby = _extract_pool_strategies(pool)
        if not strategies:
            return ActivePoolResult(
                asof_timestamp=parse_datetime(asof_timestamp, default_tz="UTC"),
                current_regime=current_regime,
                ranking_formula=cfg.weights.formula,
            )

        max_active = cfg.max_active if cfg.max_active is not None else max(1, inferred_max_active)
        max_standby = cfg.max_standby if cfg.max_standby is not None else inferred_max_standby

        strategy_ids = [item.strategy_id for item in strategies]
        global_raw = {sid: float(global_scores.get(sid, cfg.default_global_score)) for sid in strategy_ids}
        regime_raw = {sid: float(regime_fit_scores.get(sid, cfg.default_regime_fit)) for sid in strategy_ids}
        recent_raw = {
            sid: float(cfg.default_recent_score if recent_scores is None else recent_scores.get(sid, cfg.default_recent_score))
            for sid in strategy_ids
        }
        penalty_raw = {
            sid: max(
                0.0,
                float(
                    cfg.default_degradation_penalty
                    if degradation_scores is None
                    else degradation_scores.get(sid, cfg.default_degradation_penalty)
                ),
            )
            for sid in strategy_ids
        }

        global_norm = _minmax_normalize(global_raw)
        regime_norm = _minmax_normalize(regime_raw)
        recent_norm = _minmax_normalize(recent_raw)
        penalty_norm = _minmax_normalize(penalty_raw)

        previous_status = {item.strategy_id: item.status for item in strategies}
        rows: list[dict[str, Any]] = []
        for strategy_id in strategy_ids:
            component_global = global_norm.get(strategy_id, cfg.default_global_score)
            component_regime = regime_norm.get(strategy_id, cfg.default_regime_fit)
            component_recent = recent_norm.get(strategy_id, cfg.default_recent_score)
            component_penalty = penalty_norm.get(strategy_id, cfg.default_degradation_penalty)

            contribution_global = cfg.weights.global_score_weight * component_global
            contribution_regime = cfg.weights.regime_fit_weight * component_regime
            contribution_recent = cfg.weights.recent_score_weight * component_recent
            contribution_penalty = cfg.weights.degradation_penalty_weight * component_penalty
            ranking_score = contribution_global + contribution_regime + contribution_recent - contribution_penalty

            rows.append(
                {
                    "strategy_id": strategy_id,
                    "previous_status": previous_status.get(strategy_id, "inactive"),
                    "global_score": component_global,
                    "regime_fit": component_regime,
                    "recent_score": component_recent,
                    "degradation_penalty": component_penalty,
                    "ranking_score": ranking_score,
                    "contribution_global": contribution_global,
                    "contribution_regime": contribution_regime,
                    "contribution_recent": contribution_recent,
                    "contribution_penalty": contribution_penalty,
                    "raw_components": {
                        "global_score_raw": global_raw[strategy_id],
                        "regime_fit_raw": regime_raw[strategy_id],
                        "recent_score_raw": recent_raw[strategy_id],
                        "degradation_penalty_raw": penalty_raw[strategy_id],
                    },
                }
            )

        rows.sort(key=lambda row: (-float(row["ranking_score"]), str(row["strategy_id"])))
        _assign_status_by_rank(rows=rows, max_active=max_active, max_standby=max_standby)
        weights = _active_weight_map(rows)

        active: list[ActiveStrategy] = []
        standby: list[ActiveStrategy] = []
        inactive: list[ActiveStrategy] = []
        breakdown: list[StrategyRankingBreakdown] = []
        for row in rows:
            strategy = ActiveStrategy(
                strategy_id=str(row["strategy_id"]),
                weight=weights.get(str(row["strategy_id"]), 0.0),
                status=str(row["status"]),
                reason=str(row["reason"]),
                rank=int(row["rank"]),
                ranking_score=float(row["ranking_score"]),
                component_scores={
                    "global_score": float(row["global_score"]),
                    "regime_fit": float(row["regime_fit"]),
                    "recent_score": float(row["recent_score"]),
                    "degradation_penalty": float(row["degradation_penalty"]),
                },
                metadata={
                    "previous_status": row["previous_status"],
                    "raw_components": dict(row["raw_components"]),
                },
            )
            if strategy.status == "active":
                active.append(strategy)
            elif strategy.status == "standby":
                standby.append(strategy)
            else:
                inactive.append(strategy)

            breakdown.append(
                StrategyRankingBreakdown(
                    strategy_id=strategy.strategy_id,
                    rank=int(row["rank"]),
                    status=strategy.status,
                    global_score=float(row["global_score"]),
                    regime_fit=float(row["regime_fit"]),
                    recent_score=float(row["recent_score"]),
                    degradation_penalty=float(row["degradation_penalty"]),
                    ranking_score=float(row["ranking_score"]),
                    contribution_global=float(row["contribution_global"]),
                    contribution_regime=float(row["contribution_regime"]),
                    contribution_recent=float(row["contribution_recent"]),
                    contribution_penalty=float(row["contribution_penalty"]),
                    reason=str(row["reason"]),
                )
            )

        asof = parse_datetime(asof_timestamp, default_tz="UTC")
        return ActivePoolResult(
            asof_timestamp=asof,
            current_regime=current_regime,
            ranking_formula=cfg.weights.formula,
            active=active,
            standby=standby,
            inactive=inactive,
            breakdown=breakdown,
            report={
                "candidate_count": len(rows),
                "active_count": len(active),
                "standby_count": len(standby),
                "inactive_count": len(inactive),
                "rerank_mode": "continuous_evaluation",
            },
        )


def _extract_pool_strategies(
    pool: ActivePoolResult | Sequence[ActiveStrategy],
) -> tuple[list[ActiveStrategy], int, int]:
    """Extract ordered strategies and inferred active/standby capacities."""

    if isinstance(pool, ActivePoolResult):
        return pool.all_strategies, len(pool.active), len(pool.standby)

    items = list(pool)
    items.sort(key=lambda item: ((item.rank if item.rank is not None else 10_000), item.strategy_id))
    active = sum(1 for item in items if item.status == "active")
    standby = sum(1 for item in items if item.status == "standby")
    return items, active, standby


def _assign_status_by_rank(*, rows: list[dict[str, Any]], max_active: int, max_standby: int) -> None:
    """Assign active/standby/inactive by rank cutoffs."""

    standby_cutoff = max_active + max_standby
    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx
        if idx <= max_active:
            row["status"] = "active"
            row["reason"] = "reranked_top_active_bucket"
        elif idx <= standby_cutoff:
            row["status"] = "standby"
            row["reason"] = "reranked_to_standby_bucket"
        else:
            row["status"] = "inactive"
            row["reason"] = "reranked_below_standby_bucket"


def _active_weight_map(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Build normalized weights for active strategies only."""

    active_rows = [row for row in rows if row.get("status") == "active"]
    if not active_rows:
        return {}
    positive = [max(0.0, float(row.get("ranking_score", 0.0))) for row in active_rows]
    total = sum(positive)
    if total <= 0.0:
        uniform = 1.0 / float(len(active_rows))
        return {str(row["strategy_id"]): uniform for row in active_rows}
    return {
        str(row["strategy_id"]): max(0.0, float(row.get("ranking_score", 0.0))) / total
        for row in active_rows
    }


def _minmax_normalize(values: Mapping[str, float]) -> dict[str, float]:
    """Deterministic min-max normalization."""

    if not values:
        return {}
    casted = {key: float(value) for key, value in values.items()}
    min_value = min(casted.values())
    max_value = max(casted.values())
    if max_value == min_value:
        return {key: 0.5 for key in casted}
    span = max_value - min_value
    return {key: (value - min_value) / span for key, value in casted.items()}
