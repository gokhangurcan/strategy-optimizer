"""Active strategy pool assembly and dynamic ranking.

Ranking formula (default):
    rank = 0.45*global + 0.35*regime_fit + 0.15*recent - 0.05*degradation_penalty
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Sequence

from app.utils import parse_datetime
from adaptation.models import (
    ActivePoolConfig,
    ActivePoolResult,
    ActiveStrategy,
    StrategyRankingBreakdown,
)
from evaluation.models import EvaluationResult
from evolution.models import SelectionResult
from regime.compatibility import RegimeCompatibilityEngine, StrategyRegimeStats
from regime.models import CurrentRegimeSummary, RegimeCompatibility
from strategies.models import StrategyResult


@dataclass(slots=True)
class ActivePoolAssembler:
    """Build active/standby/inactive pools from selection and regime context."""

    config: ActivePoolConfig = field(default_factory=ActivePoolConfig)
    compatibility_engine: RegimeCompatibilityEngine = field(default_factory=RegimeCompatibilityEngine)

    def assemble(
        self,
        *,
        selection_result: SelectionResult,
        evaluation_history: Sequence[StrategyResult | EvaluationResult | Mapping[str, Any]] = (),
        current_regime: CurrentRegimeSummary | None = None,
        asof_timestamp: datetime,
        compatibility: list[RegimeCompatibility] | None = None,
        recent_scores: Mapping[str, float] | None = None,
        degradation_penalties: Mapping[str, float] | None = None,
        config: ActivePoolConfig | None = None,
    ) -> ActivePoolResult:
        """Build explainable active strategy pool with weighted active allocation."""

        cfg = config or self.config
        cfg.validate()

        asof = parse_datetime(asof_timestamp, default_tz="UTC")
        regime_summary = current_regime or _neutral_regime(asof)
        candidate_ids = self._collect_candidate_ids(selection_result=selection_result, config=cfg)
        if not candidate_ids:
            return ActivePoolResult(
                asof_timestamp=asof,
                current_regime=regime_summary.dominant_regime,
                ranking_formula=cfg.weights.formula,
            )

        history_stats = self.compatibility_engine.build_historical_mapping(evaluation_history)
        global_raw = self._build_global_score_map(
            candidate_ids=candidate_ids,
            selection_result=selection_result,
            history_stats=history_stats,
        )
        regime_raw = self._build_regime_fit_map(
            candidate_ids=candidate_ids,
            regime_summary=regime_summary,
            history_stats=history_stats,
            global_raw=global_raw,
            compatibility=compatibility,
            asof_timestamp=asof,
        )
        recent_raw = self._build_recent_score_map(candidate_ids=candidate_ids, recent_scores=recent_scores, config=cfg)
        penalty_raw = self._build_degradation_penalty_map(
            candidate_ids=candidate_ids,
            degradation_penalties=degradation_penalties,
            config=cfg,
        )

        global_norm = _minmax_normalize(global_raw)
        regime_norm = _minmax_normalize(regime_raw)
        recent_norm = _minmax_normalize(recent_raw)
        penalty_norm = _minmax_normalize(penalty_raw)

        ranked_rows: list[dict[str, Any]] = []
        for strategy_id in candidate_ids:
            component_global = global_norm.get(strategy_id, 0.5)
            component_regime = regime_norm.get(strategy_id, 0.5)
            component_recent = recent_norm.get(strategy_id, 0.5) if cfg.recent_score_enabled else cfg.default_recent_score
            component_penalty = (
                penalty_norm.get(strategy_id, 0.0) if cfg.degradation_penalty_enabled else cfg.default_degradation_penalty
            )

            contribution_global = cfg.weights.global_score_weight * component_global
            contribution_regime = cfg.weights.regime_fit_weight * component_regime
            contribution_recent = cfg.weights.recent_score_weight * component_recent
            contribution_penalty = cfg.weights.degradation_penalty_weight * component_penalty
            ranking_score = contribution_global + contribution_regime + contribution_recent - contribution_penalty

            ranked_rows.append(
                {
                    "strategy_id": strategy_id,
                    "global_score": component_global,
                    "regime_fit": component_regime,
                    "recent_score": component_recent,
                    "degradation_penalty": component_penalty,
                    "ranking_score": float(ranking_score),
                    "contribution_global": float(contribution_global),
                    "contribution_regime": float(contribution_regime),
                    "contribution_recent": float(contribution_recent),
                    "contribution_penalty": float(contribution_penalty),
                    "raw_components": {
                        "global_score_raw": global_raw.get(strategy_id, 0.0),
                        "regime_fit_raw": regime_raw.get(strategy_id, 0.0),
                        "recent_score_raw": recent_raw.get(strategy_id, cfg.default_recent_score),
                        "degradation_penalty_raw": penalty_raw.get(strategy_id, cfg.default_degradation_penalty),
                    },
                }
            )

        ranked_rows.sort(key=lambda row: (-row["ranking_score"], row["strategy_id"]))
        self._assign_statuses(ranked_rows=ranked_rows, config=cfg)
        active_weights = self._build_active_weights(ranked_rows=ranked_rows)

        active: list[ActiveStrategy] = []
        standby: list[ActiveStrategy] = []
        inactive: list[ActiveStrategy] = []
        breakdown: list[StrategyRankingBreakdown] = []
        for row in ranked_rows:
            strategy = ActiveStrategy(
                strategy_id=row["strategy_id"],
                weight=active_weights.get(row["strategy_id"], 0.0),
                status=row["status"],
                reason=row["reason"],
                rank=row["rank"],
                ranking_score=row["ranking_score"],
                component_scores={
                    "global_score": row["global_score"],
                    "regime_fit": row["regime_fit"],
                    "recent_score": row["recent_score"],
                    "degradation_penalty": row["degradation_penalty"],
                },
                metadata={
                    "raw_components": row["raw_components"],
                    "contributions": {
                        "global": row["contribution_global"],
                        "regime_fit": row["contribution_regime"],
                        "recent": row["contribution_recent"],
                        "degradation_penalty": row["contribution_penalty"],
                    },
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
                    strategy_id=row["strategy_id"],
                    rank=row["rank"],
                    status=row["status"],
                    global_score=row["global_score"],
                    regime_fit=row["regime_fit"],
                    recent_score=row["recent_score"],
                    degradation_penalty=row["degradation_penalty"],
                    ranking_score=row["ranking_score"],
                    contribution_global=row["contribution_global"],
                    contribution_regime=row["contribution_regime"],
                    contribution_recent=row["contribution_recent"],
                    contribution_penalty=row["contribution_penalty"],
                    reason=row["reason"],
                )
            )

        return ActivePoolResult(
            asof_timestamp=asof,
            current_regime=regime_summary.dominant_regime,
            ranking_formula=cfg.weights.formula,
            active=active,
            standby=standby,
            inactive=inactive,
            breakdown=breakdown,
            report={
                "candidate_count": len(candidate_ids),
                "active_count": len(active),
                "standby_count": len(standby),
                "inactive_count": len(inactive),
                "regime_tags": list(regime_summary.tags),
                "step_25_note": (
                    "selection -> historical mapping -> regime-fit scoring -> normalized dynamic ranking -> "
                    "status assignment(active/standby/inactive) -> active weight allocation"
                ),
            },
        )

    def _collect_candidate_ids(self, *, selection_result: SelectionResult, config: ActivePoolConfig) -> list[str]:
        """Collect deterministic candidate universe from elite/survivor pools."""

        ordered: list[str] = []
        seen: set[str] = set()

        elite_ids = selection_result.elite_pool.ids if selection_result.elite_pool.candidates else selection_result.elite_ids
        for strategy_id in elite_ids:
            if strategy_id not in seen:
                ordered.append(strategy_id)
                seen.add(strategy_id)

        if config.include_survivors:
            survivor_ids = (
                selection_result.survivor_pool.ids
                if selection_result.survivor_pool.candidates
                else selection_result.survivor_ids
            )
            for strategy_id in survivor_ids:
                if strategy_id not in seen:
                    ordered.append(strategy_id)
                    seen.add(strategy_id)
        return ordered

    def _build_global_score_map(
        self,
        *,
        candidate_ids: Sequence[str],
        selection_result: SelectionResult,
        history_stats: Mapping[str, StrategyRegimeStats],
    ) -> dict[str, float]:
        """Resolve global strategy quality from selection pool + history fallback."""

        from_selection: dict[str, float] = {}
        for candidate in selection_result.elite_pool.candidates:
            from_selection[candidate.strategy_id] = float(candidate.final_score)
        for candidate in selection_result.survivor_pool.candidates:
            from_selection.setdefault(candidate.strategy_id, float(candidate.final_score))

        out: dict[str, float] = {}
        for strategy_id in candidate_ids:
            if strategy_id in from_selection:
                out[strategy_id] = float(from_selection[strategy_id])
            elif strategy_id in history_stats:
                out[strategy_id] = float(history_stats[strategy_id].global_score)
            else:
                out[strategy_id] = 0.0
        return out

    def _build_regime_fit_map(
        self,
        *,
        candidate_ids: Sequence[str],
        regime_summary: CurrentRegimeSummary,
        history_stats: Mapping[str, StrategyRegimeStats],
        global_raw: Mapping[str, float],
        compatibility: list[RegimeCompatibility] | None,
        asof_timestamp: datetime,
    ) -> dict[str, float]:
        """Resolve regime-fit component from explicit compatibility or history engine."""

        if compatibility:
            explicit_map = {item.strategy_id: float(item.score) for item in compatibility}
            missing = [strategy_id for strategy_id in candidate_ids if strategy_id not in explicit_map]
            if missing:
                inferred = self.compatibility_engine.score_candidates(
                    strategy_ids=missing,
                    current_regime=regime_summary,
                    history=history_stats,
                    global_scores=global_raw,
                    asof_timestamp=asof_timestamp,
                )
                for item in inferred:
                    explicit_map[item.strategy_id] = float(item.score)
            return {strategy_id: explicit_map.get(strategy_id, 0.0) for strategy_id in candidate_ids}

        inferred = self.compatibility_engine.score_candidates(
            strategy_ids=list(candidate_ids),
            current_regime=regime_summary,
            history=history_stats,
            global_scores=global_raw,
            asof_timestamp=asof_timestamp,
        )
        return {item.strategy_id: float(item.score) for item in inferred}

    def _build_recent_score_map(
        self,
        *,
        candidate_ids: Sequence[str],
        recent_scores: Mapping[str, float] | None,
        config: ActivePoolConfig,
    ) -> dict[str, float]:
        """Resolve recent-performance component map."""

        out: dict[str, float] = {}
        for strategy_id in candidate_ids:
            if recent_scores is None or strategy_id not in recent_scores:
                out[strategy_id] = config.default_recent_score
            else:
                out[strategy_id] = float(recent_scores[strategy_id])
        return out

    def _build_degradation_penalty_map(
        self,
        *,
        candidate_ids: Sequence[str],
        degradation_penalties: Mapping[str, float] | None,
        config: ActivePoolConfig,
    ) -> dict[str, float]:
        """Resolve degradation-penalty component map."""

        out: dict[str, float] = {}
        for strategy_id in candidate_ids:
            if degradation_penalties is None or strategy_id not in degradation_penalties:
                out[strategy_id] = config.default_degradation_penalty
            else:
                out[strategy_id] = max(0.0, float(degradation_penalties[strategy_id]))
        return out

    def _assign_statuses(self, *, ranked_rows: list[dict[str, Any]], config: ActivePoolConfig) -> None:
        """Assign active/standby/inactive statuses by rank order."""

        active_cutoff = config.max_active
        standby_cutoff = config.max_active + config.max_standby

        for idx, row in enumerate(ranked_rows, start=1):
            row["rank"] = idx
            if idx <= active_cutoff:
                row["status"] = "active"
                row["reason"] = "selected_for_active_pool_by_composite_rank"
            elif idx <= standby_cutoff:
                row["status"] = "standby"
                row["reason"] = "kept_as_standby_for_failover_or_rotation"
            else:
                row["status"] = "inactive"
                row["reason"] = "below_active_standby_rank_cutoff"

    def _build_active_weights(self, *, ranked_rows: list[dict[str, Any]]) -> dict[str, float]:
        """Compute normalized weights for active strategies only."""

        active_rows = [row for row in ranked_rows if row["status"] == "active"]
        if not active_rows:
            return {}

        positive_scores = [max(0.0, float(row["ranking_score"])) for row in active_rows]
        total = sum(positive_scores)
        if total <= 0.0:
            uniform = 1.0 / float(len(active_rows))
            return {row["strategy_id"]: uniform for row in active_rows}
        return {
            row["strategy_id"]: max(0.0, float(row["ranking_score"])) / total
            for row in active_rows
        }


def _neutral_regime(asof_timestamp: datetime) -> CurrentRegimeSummary:
    """Build neutral fallback regime summary."""

    return CurrentRegimeSummary(
        asof_timestamp=asof_timestamp,
        lookback_bars=1,
        current_label=None,
        dominant_regime="range",
        dominant_volatility="normal volatility",
        dominant_pattern="neutral",
        confidence=0.0,
        regime_distribution={"range": 1.0},
        volatility_distribution={"normal volatility": 1.0},
        pattern_distribution={"neutral": 1.0},
        tags=("range", "normal volatility"),
    )


def _minmax_normalize(values: Mapping[str, float]) -> dict[str, float]:
    """Deterministic min-max normalization to [0, 1]."""

    if not values:
        return {}
    casted = {key: float(value) for key, value in values.items()}
    min_value = min(casted.values())
    max_value = max(casted.values())
    if max_value == min_value:
        return {key: 0.5 for key in casted.keys()}
    scale = max_value - min_value
    return {key: (value - min_value) / scale for key, value in casted.items()}
