"""Models used by the local dashboard server."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Event, RLock
from typing import Any


@dataclass(slots=True)
class DashboardJobConfig:
    """User-selected runtime settings for one dashboard research job."""

    source_path: str
    source_type: str
    symbol: str
    timeframe: str
    asof_timestamp: datetime | None = None
    cycle_interval_seconds: float = 1.0
    max_cycles: int | None = None
    max_candidates: int | None = None
    max_no_new_candidate_cycles: int = 3


@dataclass(slots=True)
class StrategyTableRow:
    """Leaderboard row rendered in dashboard table."""

    strategy_id: str
    fingerprint: str = ""
    family: str = ""
    template_name: str = ""
    symbol: str = ""
    timeframe: str = ""
    dataset_key: str = ""
    generation: int = 0
    cycle_index: int = 0
    cycle_found: int = 0
    status: str = "candidate"
    source_type: str = "seed"
    parent_id: str = ""
    raw_score: float = 0.0
    quality_adjusted_score: float = 0.0
    leaderboard_score: float = 0.0
    ranking_score: float = 0.0
    final_score: float = 0.0
    net_profit: float = 0.0
    total_return: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    win_rate: float = 0.0
    max_drawdown: float = 0.0
    recovery_factor: float = 0.0
    total_trades: int = 0
    consistency_score: float = 0.0
    robustness_score: float = 0.0
    sample_quality: float = 0.0
    positive_segment_ratio: float = 0.0
    passed_folds: int = 0
    fold_count: int = 0
    first_seen_cycle: int = 0
    best_seen_cycle: int = 0
    rank: int = 0
    first_seen_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    best_seen_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        """Serialize leaderboard row."""

        return {
            "strategy_id": self.strategy_id,
            "fingerprint": self.fingerprint,
            "family": self.family,
            "template_name": self.template_name,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "dataset_key": self.dataset_key,
            "generation": self.generation,
            "cycle_index": self.cycle_index,
            "cycle_found": self.cycle_found,
            "status": self.status,
            "source_type": self.source_type,
            "parent_id": self.parent_id,
            "raw_score": self.raw_score,
            "quality_adjusted_score": self.quality_adjusted_score,
            "leaderboard_score": self.leaderboard_score,
            "ranking_score": self.ranking_score,
            "final_score": self.final_score,
            "net_profit": self.net_profit,
            "total_return": self.total_return,
            "profit_factor": self.profit_factor,
            "expectancy": self.expectancy,
            "win_rate": self.win_rate,
            "max_drawdown": self.max_drawdown,
            "recovery_factor": self.recovery_factor,
            "total_trades": self.total_trades,
            "consistency_score": self.consistency_score,
            "robustness_score": self.robustness_score,
            "sample_quality": self.sample_quality,
            "positive_segment_ratio": self.positive_segment_ratio,
            "passed_folds": self.passed_folds,
            "fold_count": self.fold_count,
            "first_seen_cycle": self.first_seen_cycle,
            "best_seen_cycle": self.best_seen_cycle,
            "rank": self.rank,
            "first_seen_at": self.first_seen_at.isoformat(),
            "first_seen_time": self.first_seen_at.isoformat(),
            "best_seen_at": self.best_seen_at.isoformat(),
            "last_updated": self.last_updated.isoformat(),
            "last_updated_time": self.last_updated.isoformat(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StrategyTableRow":
        """Deserialize leaderboard row with backward-compatible defaults."""

        def _finite_float(key: str, default: float = 0.0) -> float:
            try:
                value = float(payload.get(key, default))
            except (TypeError, ValueError):
                return float(default)
            return value if math.isfinite(value) else float(default)

        def _parse_dt(*keys: str) -> datetime:
            raw = None
            for key in keys:
                raw = payload.get(key)
                if isinstance(raw, str) and raw:
                    break
                raw = None
            if isinstance(raw, str) and raw:
                try:
                    return datetime.fromisoformat(raw)
                except ValueError:
                    return datetime.now(timezone.utc)
            return datetime.now(timezone.utc)

        first_seen_at = _parse_dt("first_seen_at", "first_seen_time")
        best_seen_at = _parse_dt("best_seen_at")
        last_updated = _parse_dt("last_updated", "last_updated_time")
        ranking_score = _finite_float("ranking_score")
        final_score = _finite_float("final_score")
        raw_score = _finite_float("raw_score", ranking_score)
        quality_adjusted_score = _finite_float("quality_adjusted_score", final_score)
        leaderboard_score = _finite_float("leaderboard_score", final_score)

        raw_parent = payload.get("parent_id", "")
        parent_id = "" if raw_parent in (None, "", "None") else str(raw_parent)

        return cls(
            strategy_id=str(payload.get("strategy_id", "")),
            fingerprint=str(payload.get("fingerprint", "")),
            family=str(payload.get("family", "")),
            template_name=str(payload.get("template_name", "")),
            symbol=str(payload.get("symbol", "")),
            timeframe=str(payload.get("timeframe", "")),
            dataset_key=str(payload.get("dataset_key", "")),
            generation=int(payload.get("generation", 0)),
            cycle_index=int(payload.get("cycle_index", 0)),
            cycle_found=int(payload.get("cycle_found", payload.get("cycle_index", 0))),
            status=str(payload.get("status", "candidate")),
            source_type=str(payload.get("source_type", payload.get("mutation_type", "seed"))),
            parent_id=parent_id,
            raw_score=raw_score,
            quality_adjusted_score=quality_adjusted_score,
            leaderboard_score=leaderboard_score,
            ranking_score=ranking_score,
            final_score=final_score,
            net_profit=_finite_float("net_profit"),
            total_return=_finite_float("total_return"),
            profit_factor=_finite_float("profit_factor"),
            expectancy=_finite_float("expectancy"),
            win_rate=_finite_float("win_rate"),
            max_drawdown=_finite_float("max_drawdown"),
            recovery_factor=_finite_float("recovery_factor"),
            total_trades=int(payload.get("total_trades", 0)),
            consistency_score=_finite_float("consistency_score"),
            robustness_score=_finite_float("robustness_score"),
            sample_quality=_finite_float("sample_quality"),
            positive_segment_ratio=_finite_float("positive_segment_ratio"),
            passed_folds=int(payload.get("passed_folds", 0)),
            fold_count=int(payload.get("fold_count", 0)),
            first_seen_cycle=int(payload.get("first_seen_cycle", payload.get("cycle_found", payload.get("cycle_index", 0)))),
            best_seen_cycle=int(payload.get("best_seen_cycle", payload.get("cycle_found", payload.get("cycle_index", 0)))),
            rank=int(payload.get("rank", 0)),
            first_seen_at=first_seen_at,
            best_seen_at=best_seen_at,
            last_updated=last_updated,
        )


@dataclass(slots=True)
class TradeView:
    """Trade payload used by strategy detail panel."""

    fold_id: str
    trade_id: str
    side: str
    entry_ts: datetime
    exit_ts: datetime
    entry_px: float
    exit_px: float
    net_pnl: float
    return_pct: float
    exit_reason: str
    holding_bars: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize trade detail."""

        return {
            "fold_id": self.fold_id,
            "trade_id": self.trade_id,
            "side": self.side,
            "entry_ts": self.entry_ts.isoformat(),
            "exit_ts": self.exit_ts.isoformat(),
            "entry_px": self.entry_px,
            "exit_px": self.exit_px,
            "net_pnl": self.net_pnl,
            "return_pct": self.return_pct,
            "exit_reason": self.exit_reason,
            "holding_bars": self.holding_bars,
        }


@dataclass(slots=True)
class StrategyDetailSnapshot:
    """Detailed strategy payload for chart and report views."""

    strategy_id: str
    family: str
    template_name: str
    generation: int
    cycle_index: int
    status: str
    row: StrategyTableRow
    component_scores: dict[str, float] = field(default_factory=dict)
    quality_reasons: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    backtest_settings: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    bars: list[dict[str, Any]] = field(default_factory=list)
    trades: list[TradeView] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize detailed strategy payload."""

        return {
            "strategy_id": self.strategy_id,
            "family": self.family,
            "template_name": self.template_name,
            "generation": self.generation,
            "cycle_index": self.cycle_index,
            "status": self.status,
            "row": self.row.to_dict(),
            "component_scores": dict(self.component_scores),
            "quality_reasons": list(self.quality_reasons),
            "params": dict(self.params),
            "backtest_settings": dict(self.backtest_settings),
            "summary": dict(self.summary),
            "diagnostics": dict(self.diagnostics),
            "bars": list(self.bars),
            "trades": [item.to_dict() for item in self.trades],
        }


@dataclass(slots=True)
class DashboardCycleSnapshot:
    """Compact summary of one completed research cycle."""

    job_id: str
    cycle_index: int = 0
    generation: int = 0
    symbol: str = ""
    timeframe: str = ""
    dataset_key: str = ""
    candidates_generated: int = 0
    candidates_skipped_duplicate: int = 0
    candidates_tested: int = 0
    candidates_failed: int = 0
    generated_total: int = 0
    duplicate_skipped: int = 0
    invalid_skipped: int = 0
    viability_failed: int = 0
    selected_for_backtest: int = 0
    children_created: int = 0
    unique_children_created: int = 0
    mutation_created: int = 0
    crossover_created: int = 0
    novelty_created: int = 0
    empty_cycle_reason: str | None = None
    fallback_mode: str = "normal"
    productive_cycle: bool = False
    candidate_yield_ratio: float = 0.0
    duplicate_ratio: float = 0.0
    novelty_success_ratio: float = 0.0
    unique_fingerprint_count: int = 0
    semantic_unique_count: int = 0
    exact_duplicates_removed: int = 0
    semantic_duplicates_removed: int = 0
    quality_filter_failures: int = 0
    passed_quality_filters_count: int = 0
    passed_fold_filters_count: int = 0
    provisional_leaderboard_count: int = 0
    final_leaderboard_count: int = 0
    provisional_existed_before_final: bool = False
    evolution_parent_count: int = 0
    survivor_count: int = 0
    elite_count: int = 0
    rejection_reason_counts: dict[str, int] = field(default_factory=dict)
    family_count_distribution: dict[str, int] = field(default_factory=dict)
    template_count_distribution: dict[str, int] = field(default_factory=dict)
    parent_child_distance_summary: dict[str, float] = field(default_factory=dict)
    diversity_report: dict[str, Any] = field(default_factory=dict)
    evolution_report: dict[str, float] = field(default_factory=dict)
    leaderboard_new_entries_count: int = 0
    leaderboard_replaced_entries_count: int = 0
    leaderboard_semantic_duplicate_count: int = 0
    best_score_this_cycle: float = 0.0
    best_score_overall: float = 0.0
    leaderboard_change_count: int = 0
    stage: str = "cycle_complete"
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    elapsed_sec: float = 0.0
    strategy_count: int = 0
    active_count: int = 0
    current_regime: str = ""
    top_strategy_id: str | None = None
    top_final_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize cycle summary."""

        return {
            "job_id": self.job_id,
            "cycle_index": self.cycle_index,
            "cycle_no": self.cycle_index,
            "generation": self.generation,
            "generation_no": self.generation,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "dataset_key": self.dataset_key,
            "candidates_generated": self.candidates_generated,
            "candidates_skipped_duplicate": self.candidates_skipped_duplicate,
            "candidates_tested": self.candidates_tested,
            "tested_total": self.candidates_tested,
            "candidates_failed": self.candidates_failed,
            "generated_total": self.generated_total or self.candidates_generated,
            "duplicate_skipped": self.duplicate_skipped or self.candidates_skipped_duplicate,
            "invalid_skipped": self.invalid_skipped,
            "viability_failed": self.viability_failed,
            "selected_for_backtest": self.selected_for_backtest,
            "children_created": self.children_created,
            "unique_children_created": self.unique_children_created,
            "mutation_created": self.mutation_created,
            "crossover_created": self.crossover_created,
            "novelty_created": self.novelty_created,
            "empty_cycle_reason": self.empty_cycle_reason,
            "fallback_mode": self.fallback_mode,
            "productive_cycle": self.productive_cycle,
            "candidate_yield_ratio": self.candidate_yield_ratio,
            "duplicate_ratio": self.duplicate_ratio,
            "novelty_success_ratio": self.novelty_success_ratio,
            "unique_fingerprint_count": self.unique_fingerprint_count,
            "semantic_unique_count": self.semantic_unique_count,
            "exact_duplicates_removed": self.exact_duplicates_removed or self.duplicate_skipped,
            "semantic_duplicates_removed": self.semantic_duplicates_removed or self.leaderboard_semantic_duplicate_count,
            "quality_filter_failures": self.quality_filter_failures,
            "passed_quality_filters_count": self.passed_quality_filters_count,
            "passed_fold_filters_count": self.passed_fold_filters_count,
            "provisional_leaderboard_count": self.provisional_leaderboard_count,
            "final_leaderboard_count": self.final_leaderboard_count,
            "provisional_existed_before_final": self.provisional_existed_before_final,
            "evolution_parent_count": self.evolution_parent_count,
            "survivor_count": self.survivor_count,
            "elite_count": self.elite_count,
            "rejection_reason_counts": dict(self.rejection_reason_counts),
            "family_count_distribution": dict(self.family_count_distribution),
            "template_count_distribution": dict(self.template_count_distribution),
            "mutated_children_count": self.mutation_created,
            "crossover_children_count": self.crossover_created,
            "novelty_children_count": self.novelty_created,
            "parent_child_distance_summary": dict(self.parent_child_distance_summary),
            "diversity_report": dict(self.diversity_report),
            "evolution_report": dict(self.evolution_report),
            "leaderboard_new_entries_count": self.leaderboard_new_entries_count,
            "leaderboard_replaced_entries_count": self.leaderboard_replaced_entries_count,
            "leaderboard_semantic_duplicate_count": self.leaderboard_semantic_duplicate_count,
            "best_score_this_cycle": self.best_score_this_cycle,
            "best_score_overall": self.best_score_overall,
            "leaderboard_change_count": self.leaderboard_change_count,
            "stage": self.stage,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat(),
            "finished_at": self.completed_at.isoformat(),
            "elapsed_sec": self.elapsed_sec,
            "strategy_count": self.strategy_count,
            "active_count": self.active_count,
            "current_regime": self.current_regime,
            "top_strategy_id": self.top_strategy_id,
            "top_final_score": self.top_final_score,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DashboardCycleSnapshot":
        """Deserialize cycle summary with backward-compatible defaults."""

        def _parse_dt(value: Any) -> datetime:
            if isinstance(value, str) and value:
                try:
                    return datetime.fromisoformat(value)
                except ValueError:
                    return datetime.now(timezone.utc)
            return datetime.now(timezone.utc)

        def _finite_float(key: str, default: float = 0.0) -> float:
            try:
                value = float(payload.get(key, default))
            except (TypeError, ValueError):
                return float(default)
            return value if math.isfinite(value) else float(default)

        def _safe_int(value: Any, default: int = 0) -> int:
            try:
                return int(value)
            except (TypeError, ValueError):
                return int(default)

        completed_at = _parse_dt(payload.get("completed_at"))
        started_at = _parse_dt(payload.get("started_at")) if payload.get("started_at") else completed_at
        try:
            top_final_fallback = float(payload.get("top_final_score", 0.0))
            if not math.isfinite(top_final_fallback):
                top_final_fallback = 0.0
        except (TypeError, ValueError):
            top_final_fallback = 0.0
        return cls(
            job_id=str(payload.get("job_id", "")),
            cycle_index=int(payload.get("cycle_index", 0)),
            generation=int(payload.get("generation", 0)),
            symbol=str(payload.get("symbol", "")),
            timeframe=str(payload.get("timeframe", "")),
            dataset_key=str(payload.get("dataset_key", "")),
            candidates_generated=int(payload.get("candidates_generated", payload.get("strategy_count", 0))),
            candidates_skipped_duplicate=int(payload.get("candidates_skipped_duplicate", 0)),
            candidates_tested=int(payload.get("candidates_tested", payload.get("strategy_count", 0))),
            candidates_failed=int(payload.get("candidates_failed", 0)),
            generated_total=int(payload.get("generated_total", payload.get("candidates_generated", 0))),
            duplicate_skipped=int(payload.get("duplicate_skipped", payload.get("candidates_skipped_duplicate", 0))),
            invalid_skipped=int(payload.get("invalid_skipped", 0)),
            viability_failed=int(payload.get("viability_failed", 0)),
            selected_for_backtest=int(payload.get("selected_for_backtest", 0)),
            children_created=int(payload.get("children_created", 0)),
            unique_children_created=int(payload.get("unique_children_created", 0)),
            mutation_created=int(payload.get("mutation_created", payload.get("mutated_children_count", 0))),
            crossover_created=int(payload.get("crossover_created", payload.get("crossover_children_count", 0))),
            novelty_created=int(payload.get("novelty_created", payload.get("novelty_children_count", 0))),
            empty_cycle_reason=(
                None
                if payload.get("empty_cycle_reason") in (None, "")
                else str(payload.get("empty_cycle_reason"))
            ),
            fallback_mode=str(payload.get("fallback_mode", "normal")),
            productive_cycle=bool(payload.get("productive_cycle", False)),
            candidate_yield_ratio=_finite_float("candidate_yield_ratio", 0.0),
            duplicate_ratio=_finite_float("duplicate_ratio", 0.0),
            novelty_success_ratio=_finite_float("novelty_success_ratio", 0.0),
            unique_fingerprint_count=int(payload.get("unique_fingerprint_count", 0)),
            semantic_unique_count=int(payload.get("semantic_unique_count", 0)),
            exact_duplicates_removed=_safe_int(
                payload.get(
                    "exact_duplicates_removed",
                    payload.get("duplicate_skipped", payload.get("candidates_skipped_duplicate", 0)),
                )
            ),
            semantic_duplicates_removed=_safe_int(
                payload.get("semantic_duplicates_removed", payload.get("leaderboard_semantic_duplicate_count", 0))
            ),
            quality_filter_failures=_safe_int(payload.get("quality_filter_failures", 0)),
            passed_quality_filters_count=_safe_int(payload.get("passed_quality_filters_count", 0)),
            passed_fold_filters_count=_safe_int(payload.get("passed_fold_filters_count", 0)),
            provisional_leaderboard_count=_safe_int(payload.get("provisional_leaderboard_count", 0)),
            final_leaderboard_count=_safe_int(payload.get("final_leaderboard_count", 0)),
            provisional_existed_before_final=bool(payload.get("provisional_existed_before_final", False)),
            evolution_parent_count=_safe_int(payload.get("evolution_parent_count", 0)),
            survivor_count=_safe_int(payload.get("survivor_count", 0)),
            elite_count=_safe_int(payload.get("elite_count", 0)),
            rejection_reason_counts={
                str(key): _safe_int(value, 0)
                for key, value in dict(payload.get("rejection_reason_counts") or {}).items()
            },
            family_count_distribution={
                str(key): int(value)
                for key, value in dict(payload.get("family_count_distribution") or {}).items()
            },
            template_count_distribution={
                str(key): int(value)
                for key, value in dict(payload.get("template_count_distribution") or {}).items()
            },
            parent_child_distance_summary={
                str(key): (
                    float(value)
                    if isinstance(value, (int, float)) and math.isfinite(float(value))
                    else 0.0
                )
                for key, value in dict(payload.get("parent_child_distance_summary") or {}).items()
            },
            diversity_report={
                str(key): value
                for key, value in dict(payload.get("diversity_report") or {}).items()
            },
            evolution_report={
                str(key): (
                    float(value)
                    if isinstance(value, (int, float)) and math.isfinite(float(value))
                    else 0.0
                )
                for key, value in dict(payload.get("evolution_report") or {}).items()
            },
            leaderboard_new_entries_count=int(payload.get("leaderboard_new_entries_count", 0)),
            leaderboard_replaced_entries_count=int(payload.get("leaderboard_replaced_entries_count", 0)),
            leaderboard_semantic_duplicate_count=int(payload.get("leaderboard_semantic_duplicate_count", 0)),
            best_score_this_cycle=_finite_float("best_score_this_cycle", top_final_fallback),
            best_score_overall=_finite_float("best_score_overall", top_final_fallback),
            leaderboard_change_count=int(payload.get("leaderboard_change_count", 0)),
            stage=str(payload.get("stage", "cycle_complete")),
            started_at=started_at,
            completed_at=completed_at,
            elapsed_sec=_finite_float("elapsed_sec", max(0.0, (completed_at - started_at).total_seconds())),
            strategy_count=int(payload.get("strategy_count", 0)),
            active_count=int(payload.get("active_count", 0)),
            current_regime=str(payload.get("current_regime", "")),
            top_strategy_id=(None if payload.get("top_strategy_id") in (None, "") else str(payload.get("top_strategy_id"))),
            top_final_score=_finite_float("top_final_score", 0.0),
        )


@dataclass(slots=True)
class DashboardJobState:
    """Mutable state tracked for one live dashboard job."""

    job_id: str
    config: DashboardJobConfig
    status: str = "created"
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    ended_at: datetime | None = None
    cycle_index: int = 0
    generation: int = 0
    current_stage: str = "idle"
    cycle_progress: float = 0.0
    cycle_total_runs: int = 0
    cycle_completed_runs: int = 0
    current_fold_id: str = ""
    current_strategy_id: str = ""
    last_stage_update: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    current_regime: str = ""
    feature_source: str = "pending"
    active_count: int = 0
    dataset_key: str = ""
    tested_fingerprint_count: int = 0
    stop_reason: str | None = None
    data_telemetry: dict[str, Any] = field(default_factory=dict)
    feature_telemetry: dict[str, Any] = field(default_factory=dict)
    leaderboard: list[StrategyTableRow] = field(default_factory=list)
    details: dict[str, StrategyDetailSnapshot] = field(default_factory=dict)
    cycle_history: list[DashboardCycleSnapshot] = field(default_factory=list)
    leaderboard_diagnostic: dict[str, Any] = field(default_factory=dict)
    last_error: str | None = None
    messages: list[str] = field(default_factory=list)
    last_terminal_stage: str = field(default="", repr=False)
    last_terminal_progress_pct: float = field(default=-1.0, repr=False)
    stop_event: Event = field(default_factory=Event, repr=False)
    lock: RLock = field(default_factory=RLock, repr=False)

    def add_message(self, message: str) -> None:
        """Append one timestamped job log line."""

        with self.lock:
            stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
            self.messages.append(f"[{stamp}] {message}")
            self.messages = self.messages[-200:]

    def to_dict(self) -> dict[str, Any]:
        """Serialize job state for API polling."""

        with self.lock:
            return {
                "job_id": self.job_id,
                "status": self.status,
                "started_at": self.started_at.isoformat(),
                "ended_at": None if self.ended_at is None else self.ended_at.isoformat(),
                "cycle_index": self.cycle_index,
                "generation": self.generation,
                "current_stage": self.current_stage,
                "cycle_progress": self.cycle_progress,
                "cycle_total_runs": self.cycle_total_runs,
                "cycle_completed_runs": self.cycle_completed_runs,
                "current_fold_id": self.current_fold_id,
                "current_strategy_id": self.current_strategy_id,
                "last_stage_update": self.last_stage_update.isoformat(),
                "current_regime": self.current_regime,
                "feature_source": self.feature_source,
                "active_count": self.active_count,
                "dataset_key": self.dataset_key,
                "tested_fingerprint_count": self.tested_fingerprint_count,
                "data_telemetry": dict(self.data_telemetry),
                "feature_telemetry": dict(self.feature_telemetry),
                "run_mode": (
                    "infinite"
                    if self.config.max_cycles is None or int(self.config.max_cycles) <= 0
                    else "finite"
                ),
                "stop_reason": self.stop_reason,
                "last_error": self.last_error,
                "messages": list(self.messages),
                "config": {
                    "source_path": self.config.source_path,
                    "source_type": self.config.source_type,
                    "symbol": self.config.symbol,
                    "timeframe": self.config.timeframe,
                    "asof_timestamp": (
                        None
                        if self.config.asof_timestamp is None
                        else self.config.asof_timestamp.isoformat()
                    ),
                    "cycle_interval_seconds": self.config.cycle_interval_seconds,
                    "max_cycles": self.config.max_cycles,
                    "max_candidates": self.config.max_candidates,
                    "max_no_new_candidate_cycles": self.config.max_no_new_candidate_cycles,
                },
                "leaderboard": [item.to_dict() for item in self.leaderboard],
                "cycle_history": [item.to_dict() for item in self.cycle_history],
                "leaderboard_diagnostic": dict(self.leaderboard_diagnostic),
            }
