"""Simplified always-on evolutionary dashboard job manager."""

from __future__ import annotations

import math
import random
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from app.container import AppContainer
from app.data_catalog import DataCatalogService
from app.logger import get_logger
from app.pandas_compat import pd
from app.utils import fingerprint_payload, generate_id, utc_now
from backtest.engine import BacktestEngine
from backtest.models import BacktestResult, BacktestSettings
from data.models import DataSlice, SegmentMetadata
from data.service import DataService
from dashboard.models import (
    DashboardCycleSnapshot,
    DashboardJobConfig,
    DashboardJobState,
    StrategyDetailSnapshot,
    StrategyTableRow,
    TradeView,
)
from dashboard.runtime_store import DashboardRuntimeStore
from evolution.crossover import StrategyCrossover
from evolution.models import CrossoverConfig, MutationConfig
from evolution.mutations import StrategyMutator
from features.schemas import FeatureBuildConfig
from indicators import IndicatorSpec
from price_action import PriceActionEventSpec
from strategies import CandidateStrategy, StrategyTemplateRegistry
from strategies.generator import StrategyConfigGenerator

TOP_LEADERBOARD_SIZE = 50
TARGET_POPULATION_SIZE = 150
MUTATION_RATIO = 0.40
CROSSOVER_RATIO = 0.30
RANDOM_RATIO = 0.20
NOVELTY_RATIO = 0.10
START_CAPITAL = 1000.0
DEFAULT_CYCLE_INTERVAL_SECONDS = 1.0


@dataclass(slots=True)
class CycleExecutionResult:
    """Cycle execution output used by the dashboard loop controller."""

    next_population: list[CandidateStrategy]
    updated_history: list[dict[str, Any]]
    no_new_candidates: bool = False
    empty_cycle_reason: str | None = None
    skipped_duplicates: int = 0
    tested_candidates: int = 0
    failed_candidates: int = 0
    generated_candidates: int = 0
    invalid_skipped: int = 0
    viability_failed: int = 0
    selected_for_backtest: int = 0
    children_created: int = 0
    unique_children_created: int = 0
    mutation_created: int = 0
    crossover_created: int = 0
    novelty_created: int = 0
    exact_duplicates_removed: int = 0
    semantic_duplicates_removed: int = 0
    quality_filter_failures: int = 0
    survivor_count: int = 0
    elite_count: int = 0
    rejection_reason_counts: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class CycleResearchPlan:
    """Exploration/exploitation plan resolved for one cycle."""

    fallback_mode: str = "normal"
    exploration_ratio: float = RANDOM_RATIO
    mutation_ratio: float = MUTATION_RATIO
    crossover_ratio: float = CROSSOVER_RATIO
    novelty_ratio: float = NOVELTY_RATIO
    fresh_target: int = 0
    evolved_target: int = 0
    exploration_passes: int = 1


@dataclass(slots=True)
class PopulationMixStats:
    mutation_created: int = 0
    crossover_created: int = 0
    random_created: int = 0
    novelty_created: int = 0
    duplicate_skipped: int = 0


@dataclass(slots=True)
class LeaderboardUpdateStats:
    new_entries: int = 0
    replaced_entries: int = 0
    improvements: int = 0


@dataclass(slots=True)
class CandidateEvaluation:
    candidate: CandidateStrategy
    row: StrategyTableRow
    detail: StrategyDetailSnapshot
    net_pnl_pct: float


@dataclass(slots=True)
class DashboardJobManager:
    """Manage long-running evolutionary jobs for the dashboard UI."""

    base_config_path: str = "configs/base.yaml"
    override_config_path: str | None = None
    _jobs: dict[str, DashboardJobState] = field(default_factory=dict, init=False, repr=False)
    _threads: dict[str, threading.Thread] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _logger: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._logger = get_logger("dashboard")

    def start_job(self, config: DashboardJobConfig) -> DashboardJobState:
        job_id = generate_id("job")
        state = DashboardJobState(job_id=job_id, config=config)
        with self._lock:
            self._jobs[job_id] = state

        thread = threading.Thread(target=self._run_job, args=(state,), daemon=True, name=f"dashboard-{job_id}")
        with self._lock:
            self._threads[job_id] = thread
        thread.start()
        return state

    def stop_job(self, job_id: str) -> bool:
        state = self.get_job(job_id)
        if state is None:
            return False
        state.stop_event.set()
        with state.lock:
            if state.status == "running":
                state.status = "stopping"
                state.stop_reason = "stopped_by_user"
                state.add_message("Stop requested by user.")
        return True

    def get_job(self, job_id: str) -> DashboardJobState | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[DashboardJobState]:
        with self._lock:
            jobs = list(self._jobs.values())
        return sorted(jobs, key=lambda item: item.started_at, reverse=True)

    def get_strategy_detail(self, job_id: str, strategy_id: str) -> StrategyDetailSnapshot | None:
        state = self.get_job(job_id)
        if state is None:
            return None
        with state.lock:
            return state.details.get(strategy_id)

    def list_data_files(self) -> list[dict[str, str]]:
        roots = self._default_catalog_roots()
        seen: set[str] = set()
        out: list[dict[str, str]] = []
        for root in roots:
            catalog = DataCatalogService(root_dir=root)
            for entry in catalog.refresh():
                normalized = str(Path(entry.file_path).resolve())
                if normalized in seen:
                    continue
                seen.add(normalized)
                out.append(
                    {
                        "path": str(entry.file_path).replace("\\", "/"),
                        "type": str(entry.file_type).lower(),
                    }
                )
        out.sort(key=lambda item: item["path"])
        return out

    def _run_job(self, state: DashboardJobState) -> None:
        with state.lock:
            state.status = "running"
            state.stop_reason = None
            state.current_stage = "initializing"
            state.cycle_progress = 0.0
            state.cycle_total_runs = 0
            state.cycle_completed_runs = 0
            state.current_fold_id = ""
            state.current_strategy_id = ""
            state.last_stage_update = utc_now()
            state.add_message(f"Starting evolutionary engine for {state.config.symbol} {state.config.timeframe}.")

        try:
            self._run_job_loop(state)
            with state.lock:
                if state.stop_reason is None:
                    state.stop_reason = "stopped_by_user" if state.stop_event.is_set() else "completed"
                state.status = "stopped" if state.stop_reason == "stopped_by_user" else "completed"
                state.current_stage = "idle"
                state.current_strategy_id = ""
                state.ended_at = utc_now()
                state.last_stage_update = utc_now()
            state.add_message(f"Job finished: {state.stop_reason}.")
        except Exception as exc:
            self._logger.exception("Dashboard job failed | job_id=%s", state.job_id)
            with state.lock:
                state.status = "failed"
                state.stop_reason = "error"
                state.last_error = str(exc)
                state.current_stage = "failed"
                state.current_strategy_id = ""
                state.ended_at = utc_now()
                state.last_stage_update = utc_now()
            state.add_message(f"Job failed: {exc}")

    def _run_job_loop(self, state: DashboardJobState) -> None:
        container = AppContainer.from_config_files(
            base_config_path=self.base_config_path,
            override_config_path=self.override_config_path,
        )
        runtime_config = container.runtime_config
        pipeline = container.build_pipeline()

        source_path, source_type = self._resolve_source_for_job(config=state.config, runtime_config=runtime_config)
        dataset_key = self._build_dataset_key(
            symbol=state.config.symbol,
            timeframe=state.config.timeframe,
            source_path=source_path,
            source_type=source_type,
        )
        with state.lock:
            state.dataset_key = dataset_key
        state.add_message(f"Resolved data source: {source_path} ({source_type})")

        data_service = DataService.with_defaults(
            source_path=source_path,
            source_type=source_type,
            timestamp_column=runtime_config.features.timestamp_column,
            timezone=runtime_config.data.timezone,
        )
        prepared = data_service.load_clean_validate(
            symbol=state.config.symbol.upper(),
            timeframe=state.config.timeframe.lower(),
            start=None,
            end=state.config.asof_timestamp,
        )
        cleaned = prepared.cleaned_frame
        if cleaned.empty:
            raise RuntimeError("No OHLCV rows loaded from data source.")

        asof_timestamp = self._resolve_asof_timestamp(cleaned, state.config.asof_timestamp)
        data_slice = self._build_research_slice(
            frame=cleaned,
            data_service=data_service,
            symbol=state.config.symbol.upper(),
            timeframe=state.config.timeframe.lower(),
        )

        runtime_store = DashboardRuntimeStore(
            root_dir=Path(runtime_config.storage.root_dir),
            dataset_key=dataset_key,
        )
        persisted_leaderboard = runtime_store.load_leaderboard(limit=TOP_LEADERBOARD_SIZE)
        persisted_cycles = runtime_store.load_cycle_summaries(limit=120)
        tested_fingerprints = runtime_store.load_tested_fingerprints()

        with state.lock:
            state.leaderboard = persisted_leaderboard
            state.cycle_history = persisted_cycles
            state.tested_fingerprint_count = len(tested_fingerprints)
            state.current_fold_id = data_slice.fold_id
            state.current_regime = "live"
            state.feature_source = "pending"
            state.data_telemetry = prepared.dataset_summary.to_dict() if prepared.dataset_summary else {}

        template_registry = StrategyTemplateRegistry()
        strategy_generator = StrategyConfigGenerator(max_structural_variants=4, max_semantic_per_group=3)
        mutation_config = MutationConfig(
            major_mode_probability=0.45,
            major_strength=2.35,
            minor_strength=0.95,
            major_rule_rewire_probability=0.40,
            edge_resample_probability=0.30,
            force_all_params_probability=0.20,
            parameter_jump_probability=0.36,
            indicator_swap_probability=0.24,
            allow_exit_mode_shift=True,
            exit_mode_shift_probability=0.22,
        )
        crossover_config = CrossoverConfig(
            enabled=True,
            crossover_rate=1.0,
            allow_cross_family=True,
            allow_cross_template=True,
            structural_crossover_probability=0.60,
            rule_structural_mix_probability=0.65,
            structural_rule_add_probability=0.45,
            structural_rule_drop_probability=0.35,
            block_mix_probability=0.50,
            entry_exit_mix_probability=0.42,
        )
        mutator = StrategyMutator(mutation_config)
        crossover = StrategyCrossover(crossover_config)
        backtest_engine = self._build_backtest_engine(runtime_config)

        seed = int(getattr(runtime_config.strategy_generation, "random_state", 42))
        population = self._generate_random_candidates(
            count=TARGET_POPULATION_SIZE,
            generation=0,
            template_registry=template_registry,
            strategy_generator=strategy_generator,
            rng=random.Random(seed + 101),
            source_type="random",
        )
        if not population:
            raise RuntimeError("Initial population generation produced zero candidates.")

        candidate_archive: dict[str, CandidateStrategy] = {}
        candidate_by_id: dict[str, CandidateStrategy] = {}
        score_by_strategy_id: dict[str, float] = {
            row.strategy_id: self._metric_value(row)
            for row in persisted_leaderboard
        }
        run_limit = (
            None
            if state.config.max_cycles is None or int(state.config.max_cycles) <= 0
            else max(1, int(state.config.max_cycles))
        )
        interval = max(0.2, float(state.config.cycle_interval_seconds or DEFAULT_CYCLE_INTERVAL_SECONDS))

        empty_streak = 0
        while not state.stop_event.is_set():
            if run_limit is not None and state.cycle_index >= run_limit:
                with state.lock:
                    state.stop_reason = "max_cycles_reached"
                state.add_message("Max cycles reached. Stopping.")
                break

            cycle_index = state.cycle_index + 1
            generation = state.generation + 1
            with state.lock:
                state.cycle_index = cycle_index
                state.generation = generation

            fallback_mode = self._fallback_mode_for_empty_streak(empty_streak)
            with state.lock:
                last_cycle = state.cycle_history[-1] if state.cycle_history else None
            if last_cycle is not None:
                last_improvement = self._finite(
                    getattr(last_cycle, "evolution_report", {}).get("improvement_rate"),
                    default=0.0,
                )
                last_best_gain = self._finite(
                    getattr(last_cycle, "evolution_report", {}).get("best_gain_pct"),
                    default=0.0,
                )
                if last_improvement < 0.05 and last_best_gain <= 0.0:
                    fallback_mode = "exploit_elites"
            plan = self._resolve_cycle_research_plan(
                runtime_config=runtime_config,
                fallback_mode=fallback_mode,
                empty_streak=empty_streak,
                current_population=population,
            )

            population, cycle_empty = self._execute_cycle(
                state=state,
                runtime_store=runtime_store,
                runtime_config=runtime_config,
                pipeline=pipeline,
                cleaned=cleaned,
                asof_timestamp=asof_timestamp,
                data_slice=data_slice,
                template_registry=template_registry,
                strategy_generator=strategy_generator,
                mutator=mutator,
                crossover=crossover,
                backtest_engine=backtest_engine,
                candidate_archive=candidate_archive,
                candidate_by_id=candidate_by_id,
                score_by_strategy_id=score_by_strategy_id,
                tested_fingerprints=tested_fingerprints,
                dataset_key=dataset_key,
                cycle_index=cycle_index,
                generation=generation,
                seed=seed,
                plan=plan,
            )

            empty_streak = (empty_streak + 1) if cycle_empty else 0
            if state.stop_event.is_set():
                break
            self._sleep_with_stop(stop_event=state.stop_event, seconds=interval)

    def _execute_cycle(
        self,
        *,
        state: DashboardJobState,
        runtime_store: DashboardRuntimeStore,
        runtime_config: Any,
        pipeline: Any,
        cleaned: pd.DataFrame,
        asof_timestamp: datetime,
        data_slice: DataSlice,
        template_registry: StrategyTemplateRegistry,
        strategy_generator: StrategyConfigGenerator,
        mutator: StrategyMutator,
        crossover: StrategyCrossover,
        backtest_engine: BacktestEngine,
        candidate_archive: dict[str, CandidateStrategy],
        candidate_by_id: dict[str, CandidateStrategy],
        score_by_strategy_id: dict[str, float],
        tested_fingerprints: set[str],
        dataset_key: str,
        cycle_index: int,
        generation: int,
        seed: int,
        plan: CycleResearchPlan,
    ) -> tuple[list[CandidateStrategy], bool]:
        started_at = utc_now()
        symbol = state.config.symbol.upper()
        timeframe = state.config.timeframe.lower()

        self._set_stage(
            state=state,
            stage="generate",
            progress=0.02,
            total_runs=TARGET_POPULATION_SIZE,
            completed_runs=0,
            message=f"Cycle {cycle_index}: generating {TARGET_POPULATION_SIZE} candidates.",
        )

        gene_pool = self._build_gene_pool(state=state, candidate_archive=candidate_archive)
        if not gene_pool:
            gene_pool = self._generate_random_candidates(
                count=max(20, int(TARGET_POPULATION_SIZE * 0.2)),
                generation=max(0, generation - 1),
                template_registry=template_registry,
                strategy_generator=strategy_generator,
                rng=random.Random(seed + cycle_index * 1231),
                source_type="random",
            )
        population, mix = self._build_next_population(
            gene_pool=gene_pool,
            generation=generation,
            template_registry=template_registry,
            strategy_generator=strategy_generator,
            mutator=mutator,
            crossover=crossover,
            rng=random.Random(seed + cycle_index * 7919),
            plan=plan,
        )
        if not population:
            population = self._generate_random_candidates(
                count=TARGET_POPULATION_SIZE,
                generation=generation,
                template_registry=template_registry,
                strategy_generator=strategy_generator,
                rng=random.Random(seed + cycle_index * 9973),
                source_type="random",
            )
        if not population:
            raise RuntimeError("Population generation failed: zero candidates.")
        population_diversity = self._population_diversity_report(population=population)
        state.add_message(
            "Cycle "
            f"{cycle_index}: diversity families={population_diversity.get('family_distribution', {})} "
            f"rule_structures={population_diversity.get('unique_rule_structures', 0)}"
        )

        self._set_stage(
            state=state,
            stage="features",
            progress=0.08,
            total_runs=len(population),
            completed_runs=0,
            message=f"Cycle {cycle_index}: building feature table.",
        )
        feature_result = self._build_features_for_population(
            feature_service=pipeline.feature_service,
            frame=cleaned,
            population=population,
            symbol=symbol,
            timeframe=timeframe,
            asof_timestamp=asof_timestamp,
        )
        feature_table = feature_result.table
        with state.lock:
            state.feature_source = feature_result.telemetry.source
            state.feature_telemetry = feature_result.telemetry.to_dict()

        evaluations, failures = self._evaluate_population(
            state=state,
            population=population,
            feature_table=feature_table,
            data_slice=data_slice,
            asof_timestamp=asof_timestamp,
            backtest_engine=backtest_engine,
            symbol=symbol,
            timeframe=timeframe,
            dataset_key=dataset_key,
            cycle_index=cycle_index,
            generation=generation,
        )
        evaluations, failures = self._rescue_empty_cycle_if_needed(
            state=state,
            evaluations=evaluations,
            failures=failures,
            template_registry=template_registry,
            strategy_generator=strategy_generator,
            backtest_engine=backtest_engine,
            data_slice=data_slice,
            cleaned=cleaned,
            asof_timestamp=asof_timestamp,
            pipeline=pipeline,
            symbol=symbol,
            timeframe=timeframe,
            dataset_key=dataset_key,
            cycle_index=cycle_index,
            generation=generation,
            seed=seed,
        )
        cycle_empty = len(evaluations) == 0
        baseline_scores = dict(score_by_strategy_id)
        parent_distance_summary, evolution_report = self._evolution_impact_report(
            evaluations=evaluations,
            baseline_scores=baseline_scores,
            candidate_by_id=candidate_by_id,
        )

        tested_records: list[dict[str, Any]] = []
        for item in evaluations:
            fp = self._stable_candidate_fingerprint(item.candidate)
            tested_fingerprints.add(fp)
            candidate_archive[fp] = item.candidate
            candidate_by_id[item.row.strategy_id] = item.candidate
            score_by_strategy_id[item.row.strategy_id] = float(item.net_pnl_pct)
            tested_records.append(
                {
                    "fingerprint": fp,
                    "strategy_id": item.row.strategy_id,
                    "cycle_index": cycle_index,
                    "generation": generation,
                    "net_pnl_pct": item.net_pnl_pct,
                }
            )
        runtime_store.append_tested_records(tested_records)

        self._set_stage(
            state=state,
            stage="select",
            progress=0.92,
            total_runs=len(population),
            completed_runs=len(population),
            message=f"Cycle {cycle_index}: updating Top {TOP_LEADERBOARD_SIZE}.",
        )

        with state.lock:
            before = list(state.leaderboard)
        best_before = max((self._metric_value(row) for row in before), default=0.0)
        after, lb_stats = self._update_top_leaderboard(
            current_rows=before,
            evaluations=evaluations,
            cycle_index=cycle_index,
        )
        details = self._merge_details(existing=state.details, evaluations=evaluations, leaderboard=after)
        runtime_store.save_leaderboard(after, limit=TOP_LEADERBOARD_SIZE)

        best_cycle = max((item.net_pnl_pct for item in evaluations), default=0.0)
        best_overall = max((self._metric_value(row) for row in after), default=0.0)
        best_gain = best_overall - best_before
        evolution_report["leaderboard_improvement_rate"] = lb_stats.improvements / max(1, len(evaluations))
        evolution_report["best_gain_pct"] = float(best_gain)
        evolution_report["mutation_impact_adjusted"] = float(
            evolution_report.get("mutation_impact_mean", 0.0) + (0.25 * best_gain)
        )
        top_strategy_id = after[0].strategy_id if after else None
        completed_at = utc_now()

        snapshot = DashboardCycleSnapshot(
            job_id=state.job_id,
            cycle_index=cycle_index,
            generation=generation,
            symbol=state.config.symbol.upper(),
            timeframe=state.config.timeframe.lower(),
            dataset_key=dataset_key,
            candidates_generated=len(population),
            candidates_skipped_duplicate=mix.duplicate_skipped,
            candidates_tested=len(evaluations),
            candidates_failed=failures,
            generated_total=len(population),
            duplicate_skipped=mix.duplicate_skipped,
            invalid_skipped=0,
            viability_failed=0,
            selected_for_backtest=len(population),
            children_created=mix.mutation_created + mix.crossover_created + mix.novelty_created,
            unique_children_created=mix.mutation_created + mix.crossover_created + mix.novelty_created,
            mutation_created=mix.mutation_created,
            crossover_created=mix.crossover_created,
            novelty_created=mix.novelty_created,
            empty_cycle_reason=None if evaluations else "no_successful_backtests",
            fallback_mode=plan.fallback_mode,
            productive_cycle=lb_stats.improvements > 0,
            candidate_yield_ratio=(len(evaluations) / len(population)) if population else 0.0,
            duplicate_ratio=(mix.duplicate_skipped / len(population)) if population else 0.0,
            novelty_success_ratio=mix.novelty_created / max(1, mix.novelty_created + mix.mutation_created + mix.crossover_created),
            unique_fingerprint_count=len({item.row.fingerprint for item in evaluations}),
            semantic_unique_count=len({(item.row.family, item.row.template_name) for item in evaluations}),
            exact_duplicates_removed=mix.duplicate_skipped,
            semantic_duplicates_removed=0,
            quality_filter_failures=0,
            passed_quality_filters_count=len(evaluations),
            passed_fold_filters_count=len(evaluations),
            provisional_leaderboard_count=len(after),
            final_leaderboard_count=len(after),
            provisional_existed_before_final=bool(before),
            evolution_parent_count=len(gene_pool),
            survivor_count=len(after),
            elite_count=min(10, len(after)),
            rejection_reason_counts={},
            family_count_distribution={
                str(key): int(value)
                for key, value in dict(population_diversity.get("family_distribution") or {}).items()
            },
            template_count_distribution={
                str(key): int(value)
                for key, value in dict(population_diversity.get("template_distribution") or {}).items()
            },
            parent_child_distance_summary=parent_distance_summary,
            diversity_report=population_diversity,
            evolution_report=evolution_report,
            leaderboard_new_entries_count=lb_stats.new_entries,
            leaderboard_replaced_entries_count=lb_stats.replaced_entries,
            leaderboard_semantic_duplicate_count=0,
            best_score_this_cycle=best_cycle,
            best_score_overall=best_overall,
            leaderboard_change_count=lb_stats.improvements,
            stage="cycle_complete",
            started_at=started_at,
            completed_at=completed_at,
            elapsed_sec=max(0.0, (completed_at - started_at).total_seconds()),
            strategy_count=len(population),
            active_count=len(after),
            current_regime="live",
            top_strategy_id=top_strategy_id,
            top_final_score=best_overall,
        )
        runtime_store.append_cycle_summary(snapshot)

        with state.lock:
            state.leaderboard = after
            state.details = details
            state.cycle_history = [*state.cycle_history, snapshot][-120:]
            state.tested_fingerprint_count = len(tested_fingerprints)
            state.active_count = len(after)
            state.current_regime = "live"
            state.leaderboard_diagnostic = {
                "cycle": cycle_index,
                "generated": len(population),
                "tested": len(evaluations),
                "best_net_pnl_pct": round(best_overall, 4),
                "improvements": lb_stats.improvements,
                "new_entries": lb_stats.new_entries,
                "replaced_entries": lb_stats.replaced_entries,
                "fallback_mode": plan.fallback_mode,
                "diversity_report": population_diversity,
                "parent_child_distance": parent_distance_summary,
                "evolution_report": evolution_report,
            }

        self._set_stage(
            state=state,
            stage="cycle_complete",
            progress=1.0,
            total_runs=len(population),
            completed_runs=len(population),
            message=(
                f"Cycle {cycle_index} done | best={best_overall:.2f}% improvements={lb_stats.improvements} "
                f"improvement_rate={evolution_report.get('improvement_rate', 0.0):.2%}"
            ),
        )
        return population, cycle_empty

    def _build_backtest_engine(self, runtime_config: Any) -> BacktestEngine:
        settings = BacktestSettings(
            fees=float(runtime_config.backtest.fees),
            slippage_bps=float(runtime_config.backtest.slippage_bps),
            leverage=float(runtime_config.backtest.leverage),
            position_sizing=str(runtime_config.backtest.position_sizing),
            initial_capital=float(START_CAPITAL),
        )
        return BacktestEngine(settings)

    def _resolve_source_for_job(self, *, config: DashboardJobConfig, runtime_config: Any) -> tuple[str, str]:
        source_path = str(config.source_path or "").strip()
        source_type = str(config.source_type or "csv").strip().lower() or "csv"
        if source_path and Path(source_path).exists():
            return source_path, source_type

        roots = [Path(getattr(runtime_config.data, "root_dir", "data")), *self._default_catalog_roots()]
        seen: set[str] = set()
        for root in roots:
            normalized = str(root.resolve())
            if normalized in seen:
                continue
            seen.add(normalized)
            catalog = DataCatalogService(root_dir=root)
            catalog.refresh()
            try:
                entry = catalog.get_dataset(symbol=config.symbol.upper(), timeframe=config.timeframe.lower())
            except Exception:
                continue
            return str(entry.file_path), str(entry.file_type).lower()

        fallback_path = str(getattr(runtime_config.data, "source_path", "")).strip()
        fallback_type = str(getattr(runtime_config.data, "source_type", "csv")).strip().lower() or "csv"
        if fallback_path and Path(fallback_path).exists():
            return fallback_path, fallback_type
        raise FileNotFoundError(f"No data source found for {config.symbol.upper()} {config.timeframe.lower()}.")

    def _build_dataset_key(self, *, symbol: str, timeframe: str, source_path: str, source_type: str) -> str:
        fp = fingerprint_payload(
            {
                "symbol": symbol.upper(),
                "timeframe": timeframe.lower(),
                "source_path": source_path,
                "source_type": source_type.lower(),
            }
        )
        return f"{symbol.lower()}_{timeframe.lower()}_{fp[:16]}"

    def _resolve_asof_timestamp(self, frame: pd.DataFrame, requested: datetime | None) -> datetime:
        ts = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True).dropna()
        if ts.empty:
            return utc_now()
        last_ts = ts.iloc[-1].to_pydatetime()
        if requested is None:
            return last_ts
        requested_ts = pd.Timestamp(requested)
        if requested_ts.tzinfo is None:
            requested_ts = requested_ts.tz_localize("UTC")
        else:
            requested_ts = requested_ts.tz_convert("UTC")
        return min(last_ts, requested_ts.to_pydatetime())

    def _build_research_slice(
        self,
        *,
        frame: pd.DataFrame,
        data_service: DataService,
        symbol: str,
        timeframe: str,
    ) -> DataSlice:
        split = data_service.build_train_test_slice(
            frame=frame,
            train_ratio=0.70,
            fold_id="fold_000",
            symbol=symbol,
            timeframe=timeframe,
        )
        if len(split.test_df) >= 100:
            return split

        size = len(frame)
        pivot = max(1, min(size - 1, int(size * 0.60)))
        train_df = frame.iloc[:pivot].copy()
        test_df = frame.iloc[pivot:].copy()
        if test_df.empty:
            test_df = frame.tail(min(100, size)).copy()
            train_df = frame.head(max(1, size - len(test_df))).copy()

        metadata = SegmentMetadata(
            segment_type="simple",
            fold_id="fold_000",
            fold_index=0,
            train_start_ts=pd.Timestamp(train_df["timestamp"].iloc[0]).to_pydatetime(),
            train_end_ts=pd.Timestamp(train_df["timestamp"].iloc[-1]).to_pydatetime(),
            test_start_ts=pd.Timestamp(test_df["timestamp"].iloc[0]).to_pydatetime(),
            test_end_ts=pd.Timestamp(test_df["timestamp"].iloc[-1]).to_pydatetime(),
            train_rows=len(train_df),
            test_rows=len(test_df),
            timeframe=timeframe,
            symbol=symbol,
        )
        return DataSlice(
            train_df=train_df,
            test_df=test_df,
            start_ts=pd.Timestamp(frame["timestamp"].iloc[0]).to_pydatetime(),
            end_ts=pd.Timestamp(frame["timestamp"].iloc[-1]).to_pydatetime(),
            fold_id="fold_000",
            metadata=metadata,
        )

    def _build_features_for_population(
        self,
        *,
        feature_service: Any,
        frame: pd.DataFrame,
        population: list[CandidateStrategy],
        symbol: str,
        timeframe: str,
        asof_timestamp: datetime,
    ) -> Any:
        config = self._feature_config_from_population(population=population, symbol=symbol, timeframe=timeframe)
        try:
            return feature_service.build_from_config_with_telemetry(
                frame=frame,
                config=config,
                asof_timestamp=asof_timestamp,
                store_in_memory=False,
            )
        except Exception:
            fallback = self._feature_config_from_population(population=[], symbol=symbol, timeframe=timeframe)
            return feature_service.build_from_config_with_telemetry(
                frame=frame,
                config=fallback,
                asof_timestamp=asof_timestamp,
                store_in_memory=False,
            )

    def _feature_config_from_population(
        self,
        *,
        population: Iterable[CandidateStrategy],
        symbol: str,
        timeframe: str,
    ) -> FeatureBuildConfig:
        _ = population
        ema_lengths = [9, 12, 20, 21, 34, 50, 55, 89]
        rsi_lengths = [14, 21]
        atr_lengths = [14, 21]
        bb_lengths = [20, 30]
        bb_stds = [2.0, 2.5]
        donchian_lengths = [20, 55]
        pivot_strengths = [3, 5]

        indicators = [
            IndicatorSpec(name="ema", params={"lengths": ema_lengths}),
            IndicatorSpec(name="rsi", params={"lengths": rsi_lengths}),
            IndicatorSpec(name="atr", params={"lengths": atr_lengths}),
            IndicatorSpec(name="bollinger", params={"lengths": bb_lengths, "std_multipliers": bb_stds}),
            IndicatorSpec(name="donchian", params={"lengths": donchian_lengths}),
        ]
        events = [
            PriceActionEventSpec(name="structure", params={"pivot_strengths": pivot_strengths, "break_mode": "close", "break_tolerance": 0.0}),
            PriceActionEventSpec(name="bias", params={"pivot_strengths": pivot_strengths, "break_mode": "close", "break_tolerance": 0.0}),
            PriceActionEventSpec(name="liquidity", params={"pivot_strengths": pivot_strengths, "tolerance": 0.001}),
            PriceActionEventSpec(name="fvg", params={"min_gap": 0.0, "min_gap_ratio": 0.0}),
        ]
        return FeatureBuildConfig(
            indicator_specs=indicators,
            price_action_specs=events,
            include_base_columns=True,
            symbol=symbol,
            timeframe=timeframe,
        )

    def _evaluate_population(
        self,
        *,
        state: DashboardJobState,
        population: list[CandidateStrategy],
        feature_table: Any,
        data_slice: DataSlice,
        asof_timestamp: datetime,
        backtest_engine: BacktestEngine,
        symbol: str,
        timeframe: str,
        dataset_key: str,
        cycle_index: int,
        generation: int,
    ) -> tuple[list[CandidateEvaluation], int]:
        results: list[CandidateEvaluation] = []
        failures = 0
        total = len(population)
        for idx, candidate in enumerate(population, start=1):
            self._set_stage(
                state=state,
                stage="backtest",
                progress=0.10 + (0.78 * ((idx - 1) / max(1, total))),
                total_runs=total,
                completed_runs=idx - 1,
                message=None,
            )
            with state.lock:
                state.current_strategy_id = candidate.strategy_id
                state.current_fold_id = data_slice.fold_id
                state.last_stage_update = utc_now()

            try:
                result = backtest_engine.run(
                    strategy=candidate,
                    feature_table=feature_table,
                    data_slice=data_slice,
                    asof_timestamp=asof_timestamp,
                )
                results.append(
                    self._evaluation_from_backtest(
                        candidate=candidate,
                        backtest_result=result,
                        data_slice=data_slice,
                        symbol=symbol,
                        timeframe=timeframe,
                        dataset_key=dataset_key,
                        cycle_index=cycle_index,
                        generation=generation,
                    )
                )
            except Exception as exc:
                failures += 1
                state.add_message(f"Backtest failed for {candidate.strategy_id}: {exc}")

            self._set_stage(
                state=state,
                stage="backtest",
                progress=0.10 + (0.78 * (idx / max(1, total))),
                total_runs=total,
                completed_runs=idx,
                message=None,
            )

        with state.lock:
            state.current_strategy_id = ""
        return results, failures

    def _rescue_empty_cycle_if_needed(
        self,
        *,
        state: DashboardJobState,
        evaluations: list[CandidateEvaluation],
        failures: int,
        template_registry: StrategyTemplateRegistry,
        strategy_generator: StrategyConfigGenerator,
        backtest_engine: BacktestEngine,
        data_slice: DataSlice,
        cleaned: pd.DataFrame,
        asof_timestamp: datetime,
        pipeline: Any,
        symbol: str,
        timeframe: str,
        dataset_key: str,
        cycle_index: int,
        generation: int,
        seed: int,
    ) -> tuple[list[CandidateEvaluation], int]:
        if evaluations:
            return evaluations, failures

        rescue_count = max(16, int(TARGET_POPULATION_SIZE * 0.15))
        state.add_message(
            f"Cycle {cycle_index}: zero successful backtests detected, running rescue batch ({rescue_count})."
        )
        rescue_population = self._generate_random_candidates(
            count=rescue_count,
            generation=generation,
            template_registry=template_registry,
            strategy_generator=strategy_generator,
            rng=random.Random(seed + cycle_index * 6151 + 17),
            source_type="rescue",
        )
        if not rescue_population:
            return evaluations, failures

        self._set_stage(
            state=state,
            stage="rescue_features",
            progress=0.78,
            total_runs=len(rescue_population),
            completed_runs=0,
            message=f"Cycle {cycle_index}: rescue feature build.",
        )
        rescue_features = self._build_features_for_population(
            feature_service=pipeline.feature_service,
            frame=cleaned,
            population=rescue_population,
            symbol=symbol,
            timeframe=timeframe,
            asof_timestamp=asof_timestamp,
        )

        rescue_eval, rescue_fail = self._evaluate_population(
            state=state,
            population=rescue_population,
            feature_table=rescue_features.table,
            data_slice=data_slice,
            asof_timestamp=asof_timestamp,
            backtest_engine=backtest_engine,
            symbol=symbol,
            timeframe=timeframe,
            dataset_key=dataset_key,
            cycle_index=cycle_index,
            generation=generation,
        )
        failures += rescue_fail
        if rescue_eval:
            state.add_message(
                f"Cycle {cycle_index}: rescue batch recovered {len(rescue_eval)} evaluated strategies."
            )
            return rescue_eval, failures
        return evaluations, failures

    def _evaluation_from_backtest(
        self,
        *,
        candidate: CandidateStrategy,
        backtest_result: BacktestResult,
        data_slice: DataSlice,
        symbol: str,
        timeframe: str,
        dataset_key: str,
        cycle_index: int,
        generation: int,
    ) -> CandidateEvaluation:
        summary = dict(backtest_result.summary or {})
        final_equity = self._finite(summary.get("final_equity"), default=START_CAPITAL)
        net_pnl_pct = ((final_equity / START_CAPITAL) - 1.0) * 100.0 if START_CAPITAL > 0 else 0.0
        net_pnl_abs = final_equity - START_CAPITAL
        total_return_pct = self._finite(summary.get("total_return_pct"), default=0.0) * 100.0
        trades = max(0, int(round(self._finite(summary.get("trade_count"), default=0.0))))
        profit_factor = self._finite(summary.get("profit_factor"), default=0.0)
        if profit_factor > 50.0:
            profit_factor = 50.0
        win_rate_pct = self._finite(summary.get("win_rate"), default=0.0) * 100.0
        drawdown_pct = self._finite(summary.get("max_drawdown_pct"), default=0.0) * 100.0
        expectancy_pct = mean([self._finite(item.return_pct, default=0.0) * 100.0 for item in backtest_result.trade_log]) if backtest_result.trade_log else 0.0
        recovery = 0.0 if drawdown_pct <= 0 else net_pnl_pct / drawdown_pct
        now = utc_now()

        row = StrategyTableRow(
            strategy_id=candidate.strategy_id,
            fingerprint=self._stable_candidate_fingerprint(candidate),
            family=candidate.config.family,
            template_name=candidate.config.template_name,
            symbol=symbol,
            timeframe=timeframe,
            dataset_key=dataset_key,
            generation=generation,
            cycle_index=cycle_index,
            cycle_found=cycle_index,
            status="tested",
            source_type=candidate.source_type,
            parent_id=str(candidate.parent_id or ""),
            raw_score=float(net_pnl_pct),
            quality_adjusted_score=float(net_pnl_pct),
            leaderboard_score=float(net_pnl_pct),
            ranking_score=float(net_pnl_pct),
            final_score=float(net_pnl_pct),
            net_profit=float(net_pnl_pct),
            total_return=float(total_return_pct),
            profit_factor=float(profit_factor),
            expectancy=float(expectancy_pct),
            win_rate=float(win_rate_pct),
            max_drawdown=float(drawdown_pct),
            recovery_factor=float(recovery),
            total_trades=int(trades),
            consistency_score=0.0,
            robustness_score=0.0,
            sample_quality=1.0,
            positive_segment_ratio=0.0,
            passed_folds=1,
            fold_count=1,
            first_seen_cycle=cycle_index,
            best_seen_cycle=cycle_index,
            rank=0,
            first_seen_at=now,
            best_seen_at=now,
            last_updated=now,
        )

        detail = StrategyDetailSnapshot(
            strategy_id=candidate.strategy_id,
            family=candidate.config.family,
            template_name=candidate.config.template_name,
            generation=generation,
            cycle_index=cycle_index,
            status="tested",
            row=row,
            component_scores={
                "net_pnl_pct": float(net_pnl_pct),
                "final_equity": float(final_equity),
                "trade_count": float(trades),
                "profit_factor": float(profit_factor),
                "win_rate_pct": float(win_rate_pct),
                "max_drawdown_pct": float(drawdown_pct),
                "expectancy_pct": float(expectancy_pct),
            },
            quality_reasons=[],
            params=dict(candidate.config.params),
            backtest_settings=dict(candidate.config.backtest_settings),
            summary={
                "start_capital": float(START_CAPITAL),
                "final_equity": float(final_equity),
                "net_pnl_usd": float(net_pnl_abs),
                "net_pnl_pct": float(net_pnl_pct),
                "return_pct": float(total_return_pct),
                "trade_count": float(trades),
                "profit_factor": float(profit_factor),
                "win_rate_pct": float(win_rate_pct),
                "max_drawdown_pct": float(drawdown_pct),
                "expectancy_pct": float(expectancy_pct),
            },
            diagnostics={
                "source_type": candidate.source_type,
                "parent_id": candidate.parent_id,
                "lineage": list(candidate.lineage),
                "fingerprint": row.fingerprint,
                "rule_explanation": {
                    "direction_filter": self._ruleset_text(candidate.config.direction_rules),
                    "entry_trigger": self._ruleset_text(candidate.config.entry_rules),
                    "optional_filters": self._ruleset_text(candidate.config.filter_rules),
                    "exit_stop": self._exit_rule_text(candidate.config.stop_rule),
                    "exit_take_profit": self._exit_rule_text(candidate.config.take_profit_rule),
                },
            },
            bars=self._build_chart_bars(data_slice=data_slice, equity_curve=backtest_result.equity_curve),
            trades=[
                TradeView(
                    fold_id=backtest_result.fold_id,
                    trade_id=trade.trade_id,
                    side=trade.side,
                    entry_ts=trade.entry_ts,
                    exit_ts=trade.exit_ts,
                    entry_px=float(trade.entry_px),
                    exit_px=float(trade.exit_px),
                    net_pnl=float(trade.net_pnl),
                    return_pct=float(trade.return_pct * 100.0),
                    exit_reason=str(trade.exit_reason),
                    holding_bars=int(trade.holding_bars),
                )
                for trade in backtest_result.trade_log
            ],
        )
        return CandidateEvaluation(candidate=candidate, row=row, detail=detail, net_pnl_pct=float(net_pnl_pct))

    def _build_chart_bars(self, *, data_slice: DataSlice, equity_curve: Any) -> list[dict[str, Any]]:
        frame = data_slice.test_df
        if frame.empty:
            return []
        tail = frame.tail(300).copy()
        for column in ("timestamp", "open", "high", "low", "close", "volume"):
            if column not in tail.columns:
                if column == "volume":
                    tail[column] = 0.0
                else:
                    return []

        equity_map: dict[str, float] = {}
        if equity_curve is not None and hasattr(equity_curve, "items"):
            try:
                for ts, value in equity_curve.items():
                    equity_map[pd.Timestamp(ts).isoformat()] = self._finite(value, default=0.0)
            except Exception:
                equity_map = {}

        bars: list[dict[str, Any]] = []
        for _, row in tail.iterrows():
            ts = pd.Timestamp(row["timestamp"]).isoformat()
            bars.append(
                {
                    "timestamp": ts,
                    "open": self._finite(row["open"], default=0.0),
                    "high": self._finite(row["high"], default=0.0),
                    "low": self._finite(row["low"], default=0.0),
                    "close": self._finite(row["close"], default=0.0),
                    "volume": self._finite(row["volume"], default=0.0),
                    "equity": equity_map.get(ts),
                }
            )
        return bars

    def _update_top_leaderboard(
        self,
        *,
        current_rows: list[StrategyTableRow],
        evaluations: list[CandidateEvaluation],
        cycle_index: int,
    ) -> tuple[list[StrategyTableRow], LeaderboardUpdateStats]:
        stats = LeaderboardUpdateStats()
        now = utc_now()

        by_fp: dict[str, StrategyTableRow] = {}
        for row in current_rows:
            key = row.fingerprint or row.strategy_id
            existing = by_fp.get(key)
            if existing is None or self._metric_value(row) > self._metric_value(existing):
                by_fp[key] = row

        for item in evaluations:
            row = item.row
            key = row.fingerprint or row.strategy_id
            existing = by_fp.get(key)
            if existing is not None:
                if self._metric_value(row) > self._metric_value(existing):
                    row.first_seen_cycle = existing.first_seen_cycle or existing.cycle_found
                    row.first_seen_at = existing.first_seen_at
                    row.best_seen_cycle = cycle_index
                    row.best_seen_at = now
                    row.last_updated = now
                    by_fp[key] = row
                    stats.improvements += 1
                continue

            if len(by_fp) < TOP_LEADERBOARD_SIZE:
                by_fp[key] = row
                stats.new_entries += 1
                stats.improvements += 1
                continue

            worst_key, worst_row = min(
                by_fp.items(),
                key=lambda pair: (self._metric_value(pair[1]), pair[1].profit_factor, pair[1].total_trades, pair[1].strategy_id),
            )
            if self._metric_value(row) > self._metric_value(worst_row):
                del by_fp[worst_key]
                by_fp[key] = row
                stats.replaced_entries += 1
                stats.improvements += 1

        rows = sorted(
            by_fp.values(),
            key=lambda row: (self._metric_value(row), row.profit_factor, row.total_trades, row.strategy_id),
            reverse=True,
        )[:TOP_LEADERBOARD_SIZE]
        for rank, row in enumerate(rows, start=1):
            row.rank = rank
            row.leaderboard_score = self._metric_value(row)
            row.final_score = self._metric_value(row)
            row.ranking_score = self._metric_value(row)
            if row.first_seen_cycle <= 0:
                row.first_seen_cycle = row.cycle_found
            if row.best_seen_cycle <= 0:
                row.best_seen_cycle = row.cycle_found
            row.last_updated = now
        return rows, stats

    def _merge_details(
        self,
        *,
        existing: dict[str, StrategyDetailSnapshot],
        evaluations: list[CandidateEvaluation],
        leaderboard: list[StrategyTableRow],
    ) -> dict[str, StrategyDetailSnapshot]:
        merged = dict(existing)
        for item in evaluations:
            merged[item.row.strategy_id] = item.detail
        keep_ids = {row.strategy_id for row in leaderboard}
        return {strategy_id: merged[strategy_id] for strategy_id in keep_ids if strategy_id in merged}

    def _build_gene_pool(self, *, state: DashboardJobState, candidate_archive: dict[str, CandidateStrategy]) -> list[CandidateStrategy]:
        with state.lock:
            rows = list(state.leaderboard)
        out: list[CandidateStrategy] = []
        seen: set[str] = set()
        for row in rows:
            candidate = candidate_archive.get(row.fingerprint)
            if candidate is None:
                continue
            fp = self._stable_candidate_fingerprint(candidate)
            if fp in seen:
                continue
            seen.add(fp)
            out.append(candidate)
        return out

    def _build_next_population(
        self,
        *,
        gene_pool: list[CandidateStrategy],
        generation: int,
        template_registry: StrategyTemplateRegistry,
        strategy_generator: StrategyConfigGenerator,
        mutator: StrategyMutator,
        crossover: StrategyCrossover,
        rng: random.Random,
        plan: CycleResearchPlan,
    ) -> tuple[list[CandidateStrategy], PopulationMixStats]:
        target = TARGET_POPULATION_SIZE
        mutation_ratio = max(0.0, float(plan.mutation_ratio))
        crossover_ratio = max(0.0, float(plan.crossover_ratio))
        random_ratio = max(0.0, float(plan.exploration_ratio))
        novelty_ratio = max(0.0, float(plan.novelty_ratio))
        total_ratio = mutation_ratio + crossover_ratio + random_ratio + novelty_ratio
        if total_ratio <= 0:
            mutation_ratio, crossover_ratio, random_ratio, novelty_ratio = MUTATION_RATIO, CROSSOVER_RATIO, RANDOM_RATIO, NOVELTY_RATIO
            total_ratio = mutation_ratio + crossover_ratio + random_ratio + novelty_ratio
        mutation_ratio /= total_ratio
        crossover_ratio /= total_ratio
        random_ratio /= total_ratio
        novelty_ratio /= total_ratio

        mutation_target = int(target * mutation_ratio)
        crossover_target = int(target * crossover_ratio)
        random_target = int(target * random_ratio)
        novelty_target = target - mutation_target - crossover_target - random_target

        stats = PopulationMixStats()
        population: list[CandidateStrategy] = []
        seen: set[str] = set()
        serial = 0

        mutations, serial = self._generate_mutation_candidates(
            gene_pool=gene_pool,
            target=mutation_target,
            generation=generation,
            mutator=mutator,
            rng=rng,
            serial_start=serial,
            novelty=False,
        )
        added, dup = self._add_unique_candidates(population, mutations, seen, target)
        stats.mutation_created += added
        stats.duplicate_skipped += dup

        crossovers, serial = self._generate_crossover_candidates(
            gene_pool=gene_pool,
            target=crossover_target,
            generation=generation,
            crossover=crossover,
            rng=rng,
            serial_start=serial,
        )
        added, dup = self._add_unique_candidates(population, crossovers, seen, target)
        stats.crossover_created += added
        stats.duplicate_skipped += dup

        randoms = self._generate_random_candidates(
            count=random_target,
            generation=generation,
            template_registry=template_registry,
            strategy_generator=strategy_generator,
            rng=rng,
            source_type="random",
        )
        added, dup = self._add_unique_candidates(population, randoms, seen, target)
        stats.random_created += added
        stats.duplicate_skipped += dup

        novelties, serial = self._generate_novelty_candidates(
            gene_pool=gene_pool,
            target=novelty_target,
            generation=generation,
            template_registry=template_registry,
            strategy_generator=strategy_generator,
            mutator=mutator,
            rng=rng,
            serial_start=serial,
        )
        added, dup = self._add_unique_candidates(population, novelties, seen, target)
        stats.novelty_created += added
        stats.duplicate_skipped += dup

        population = self._enforce_family_diversity(
            candidates=population,
            template_registry=template_registry,
            generation=generation,
            strategy_generator=strategy_generator,
            rng=rng,
            seen=seen,
        )

        attempts = 0
        while len(population) < target and attempts < 12:
            attempts += 1
            needed = target - len(population)
            filler = self._generate_random_candidates(
                count=max(needed, 10),
                generation=generation,
                template_registry=template_registry,
                strategy_generator=strategy_generator,
                rng=rng,
                source_type="random",
            )
            added, dup = self._add_unique_candidates(population, filler, seen, target)
            stats.random_created += added
            stats.duplicate_skipped += dup
            if added > 0:
                continue
            fallback, serial = self._generate_novelty_candidates(
                gene_pool=gene_pool,
                target=max(needed, 10),
                generation=generation,
                template_registry=template_registry,
                strategy_generator=strategy_generator,
                mutator=mutator,
                rng=rng,
                serial_start=serial,
            )
            added2, dup2 = self._add_unique_candidates(population, fallback, seen, target)
            stats.novelty_created += added2
            stats.duplicate_skipped += dup2
            if added2 == 0:
                break

        if not population:
            emergency = self._generate_random_candidates(
                count=target,
                generation=generation,
                template_registry=template_registry,
                strategy_generator=strategy_generator,
                rng=rng,
                source_type="random",
            )
            population = emergency[:target]

        if len(population) > target:
            population = population[:target]
        return population, stats

    def _generate_mutation_candidates(
        self,
        *,
        gene_pool: list[CandidateStrategy],
        target: int,
        generation: int,
        mutator: StrategyMutator,
        rng: random.Random,
        serial_start: int,
        novelty: bool,
    ) -> tuple[list[CandidateStrategy], int]:
        if target <= 0 or not gene_pool:
            return [], serial_start
        out: list[CandidateStrategy] = []
        serial = serial_start
        attempts = 0
        max_attempts = max(40, target * 20)
        while len(out) < target and attempts < max_attempts:
            attempts += 1
            parent = self._pick_parent_weighted(gene_pool=gene_pool, rng=rng)
            mode = "major" if rng.random() < (0.85 if novelty else 0.42) else "minor"
            child = mutator.mutate_candidate(
                parent,
                generation=generation,
                child_index=serial,
                rng=rng,
                strength=2.1 if novelty else 1.15,
                source="novelty_mutation" if novelty else "mutation",
                mode=mode,
                edge_resample=novelty or mode == "major",
                force_mutate_all=(novelty and mode == "major") or (mode == "major" and rng.random() < 0.20),
            )
            serial += 1
            if child is None:
                continue
            self._tag_candidate_source(child, "novelty" if novelty else "mutation")
            out.append(child)
        return out, serial

    def _generate_crossover_candidates(
        self,
        *,
        gene_pool: list[CandidateStrategy],
        target: int,
        generation: int,
        crossover: StrategyCrossover,
        rng: random.Random,
        serial_start: int,
    ) -> tuple[list[CandidateStrategy], int]:
        if target <= 0 or len(gene_pool) < 2:
            return [], serial_start
        out: list[CandidateStrategy] = []
        serial = serial_start
        attempts = 0
        max_attempts = max(40, target * 25)
        while len(out) < target and attempts < max_attempts:
            attempts += 1
            a = self._pick_parent_weighted(gene_pool=gene_pool, rng=rng)
            b = self._pick_parent_weighted(gene_pool=gene_pool, rng=rng, exclude_strategy_id=a.strategy_id)
            if a.strategy_id == b.strategy_id:
                continue
            child = crossover.crossover(
                a,
                b,
                generation=generation,
                child_index=serial,
                rng=rng,
                structural=rng.random() < 0.75,
                source="crossover_structural",
            )
            serial += 1
            if child is None:
                continue
            self._tag_candidate_source(child, "crossover")
            out.append(child)
        return out, serial

    def _generate_novelty_candidates(
        self,
        *,
        gene_pool: list[CandidateStrategy],
        target: int,
        generation: int,
        template_registry: StrategyTemplateRegistry,
        strategy_generator: StrategyConfigGenerator,
        mutator: StrategyMutator,
        rng: random.Random,
        serial_start: int,
    ) -> tuple[list[CandidateStrategy], int]:
        if target <= 0:
            return [], serial_start
        out: list[CandidateStrategy] = []
        serial = serial_start

        if gene_pool:
            mutations, serial = self._generate_mutation_candidates(
                gene_pool=gene_pool,
                target=max(1, int(target * 0.55)),
                generation=generation,
                mutator=mutator,
                rng=rng,
                serial_start=serial,
                novelty=True,
            )
            out.extend(mutations)

        remaining = max(0, target - len(out))
        if remaining > 0:
            extreme_count = max(1, int(remaining * 0.62))
            rare_count = max(0, remaining - extreme_count)
            extreme, serial = self._generate_extreme_candidates(
                count=extreme_count,
                generation=generation,
                template_registry=template_registry,
                rng=rng,
                serial_start=serial,
                rare_combo=False,
            )
            out.extend(extreme)
            if rare_count > 0:
                rare, serial = self._generate_extreme_candidates(
                    count=rare_count,
                    generation=generation,
                    template_registry=template_registry,
                    rng=rng,
                    serial_start=serial,
                    rare_combo=True,
                )
                out.extend(rare)

        remaining = max(0, target - len(out))
        if remaining > 0:
            random_novel = self._generate_random_candidates(
                count=remaining,
                generation=generation,
                template_registry=template_registry,
                strategy_generator=strategy_generator,
                rng=rng,
                source_type="novelty",
            )
            out.extend(random_novel)
        return out[:target], serial

    def _generate_extreme_candidates(
        self,
        *,
        count: int,
        generation: int,
        template_registry: StrategyTemplateRegistry,
        rng: random.Random,
        serial_start: int,
        rare_combo: bool,
    ) -> tuple[list[CandidateStrategy], int]:
        """Generate novelty candidates from extreme/rare parameter combinations."""

        if count <= 0:
            return [], serial_start
        names = template_registry.list_templates()
        if not names:
            return [], serial_start

        out: list[CandidateStrategy] = []
        serial = serial_start
        attempts = 0
        max_attempts = max(30, count * 10)
        while len(out) < count and attempts < max_attempts:
            attempts += 1
            template_name = names[(serial + attempts) % len(names)]
            template = template_registry.get(template_name)
            params: dict[str, Any] = {}
            for key, values in template.params.items():
                if not values:
                    continue
                params[key] = self._pick_extreme_value(values=values, rng=rng, rare_combo=rare_combo)
            strategy_id = f"{template.template_name}_g{generation}_x{serial:05d}"
            serial += 1
            try:
                config = template_registry.instantiate_config(
                    template_name=template_name,
                    params=params,
                    strategy_id=strategy_id,
                    random_state=rng.randint(1, 2_000_000_000),
                    metadata={
                        "generation": generation,
                        "source_type": "novelty_rare" if rare_combo else "novelty_extreme",
                        "evolution_source": "novelty_rare" if rare_combo else "novelty_extreme",
                        "novelty_profile": "rare_combo" if rare_combo else "extreme",
                        "first_seen_cycle": generation,
                        "first_seen_time": utc_now().isoformat(),
                    },
                )
            except Exception:
                continue
            candidate = CandidateStrategy(
                config=config,
                generation=generation,
                lineage=[template.template_name],
                source_type="novelty_rare" if rare_combo else "novelty_extreme",
            )
            self._tag_candidate_source(candidate, "novelty_rare" if rare_combo else "novelty_extreme")
            out.append(candidate)
        return out, serial

    def _pick_extreme_value(self, *, values: list[Any], rng: random.Random, rare_combo: bool) -> Any:
        """Pick extreme value from parameter value set."""

        if len(values) == 1:
            return values[0]
        numeric = [item for item in values if isinstance(item, (int, float)) and not isinstance(item, bool)]
        if len(numeric) == len(values):
            ordered = sorted(float(item) for item in numeric)
            if rare_combo and rng.random() < 0.35 and len(ordered) >= 4:
                idx = 1 if rng.random() < 0.5 else -2
            else:
                idx = 0 if rng.random() < 0.5 else -1
            chosen = ordered[idx]
            if all(isinstance(item, int) for item in values):
                return int(round(chosen))
            return float(chosen)
        ordered = sorted(values, key=lambda item: str(item))
        if rare_combo and len(ordered) > 2 and rng.random() < 0.35:
            return ordered[1 if rng.random() < 0.5 else -2]
        return ordered[0 if rng.random() < 0.5 else -1]

    def _generate_random_candidates(
        self,
        *,
        count: int,
        generation: int,
        template_registry: StrategyTemplateRegistry,
        strategy_generator: StrategyConfigGenerator,
        rng: random.Random,
        source_type: str,
        family_filter: set[str] | None = None,
    ) -> list[CandidateStrategy]:
        if count <= 0:
            return []
        names = template_registry.list_templates()
        if family_filter:
            names = [name for name in names if template_registry.get(name).family in family_filter]
        if not names:
            return []
        rng.shuffle(names)

        out: list[CandidateStrategy] = []
        template_counts: Counter[str] = Counter()
        per_template_target = max(1, int(math.ceil(count / max(1, len(names)))))
        attempts = 0
        max_attempts = max(40, count * 10)
        while len(out) < count and attempts < max_attempts:
            attempts += 1
            eligible = [name for name in names if template_counts[name] < per_template_target]
            pool = eligible if eligible else names
            min_count = min(template_counts[name] for name in pool)
            least_used = [name for name in pool if template_counts[name] == min_count]
            template_name = least_used[rng.randrange(len(least_used))]
            template = template_registry.get(template_name)
            remaining = count - len(out)
            allowed_for_template = max(1, per_template_target - template_counts[template_name]) if eligible else 2
            batch_size = min(3, max(1, remaining), allowed_for_template)
            seed = rng.randint(1, 2_000_000_000)
            result = strategy_generator.generate(
                template=template,
                parameter_space=template.params,
                generation=generation,
                max_candidates=batch_size,
                random_state=seed,
                include_candidates=True,
            )
            batch = list(result.candidate_strategies)
            if not batch:
                manual = self._manual_random_candidate(
                    template_name=template_name,
                    generation=generation,
                    serial=attempts,
                    template_registry=template_registry,
                    rng=rng,
                    source_type=source_type,
                )
                if manual is not None:
                    batch = [manual]
            for candidate in batch:
                self._tag_candidate_source(candidate, source_type)
                out.append(candidate)
                template_counts[template_name] += 1
                if len(out) >= count:
                    break

        serial = 0
        while len(out) < count and serial < (count * 4):
            serial += 1
            least = min(template_counts[name] for name in names) if names else 0
            least_used = [name for name in names if template_counts[name] == least] if names else []
            template_name = least_used[serial % len(least_used)] if least_used else names[serial % len(names)]
            manual = self._manual_random_candidate(
                template_name=template_name,
                generation=generation,
                serial=serial,
                template_registry=template_registry,
                rng=rng,
                source_type=source_type,
            )
            if manual is None:
                continue
            out.append(manual)
            template_counts[template_name] += 1
        return out[:count]

    def _manual_random_candidate(
        self,
        *,
        template_name: str,
        generation: int,
        serial: int,
        template_registry: StrategyTemplateRegistry,
        rng: random.Random,
        source_type: str,
    ) -> CandidateStrategy | None:
        try:
            template = template_registry.get(template_name)
            params: dict[str, Any] = {}
            for key, values in template.params.items():
                if values:
                    params[key] = values[rng.randrange(len(values))]
            strategy_id = f"{template.template_name}_g{generation}_rnd{serial:05d}"
            config = template_registry.instantiate_config(
                template_name=template_name,
                params=params,
                strategy_id=strategy_id,
                random_state=rng.randint(1, 2_000_000_000),
                metadata={
                    "generation": generation,
                    "source_type": source_type,
                    "evolution_source": source_type,
                    "first_seen_cycle": generation,
                    "first_seen_time": utc_now().isoformat(),
                },
            )
            candidate = CandidateStrategy(
                config=config,
                generation=generation,
                lineage=[template.template_name],
                source_type=source_type,
            )
            self._tag_candidate_source(candidate, source_type)
            return candidate
        except Exception:
            return None

    def _enforce_family_diversity(
        self,
        *,
        candidates: list[CandidateStrategy],
        template_registry: StrategyTemplateRegistry,
        generation: int,
        strategy_generator: StrategyConfigGenerator,
        rng: random.Random,
        seen: set[str],
    ) -> list[CandidateStrategy]:
        if not candidates:
            return candidates
        templates = [template_registry.get(name) for name in template_registry.list_templates()]
        all_families = sorted({template.family for template in templates})
        present = {candidate.config.family for candidate in candidates}
        missing = sorted(set(all_families) - present)

        out = list(candidates)
        counts = Counter(candidate.config.family for candidate in out)
        for family in missing:
            replacement = self._generate_random_candidates(
                count=1,
                generation=generation,
                template_registry=template_registry,
                strategy_generator=strategy_generator,
                rng=rng,
                source_type="random",
                family_filter={family},
            )
            if not replacement:
                continue
            candidate = replacement[0]
            fp = self._stable_candidate_fingerprint(candidate)
            if fp in seen:
                continue
            seen.add(fp)
            if len(out) < TARGET_POPULATION_SIZE:
                out.append(candidate)
                counts[candidate.config.family] += 1
                continue
            drop_idx = self._index_for_family_replacement(out, counts, family)
            if drop_idx is not None:
                old_family = out[drop_idx].config.family
                counts[old_family] = max(0, counts[old_family] - 1)
                out[drop_idx] = candidate
                counts[candidate.config.family] += 1

        family_count = max(1, len(all_families))
        target_per_family = max(1, int(math.floor(len(out) / family_count)))
        max_per_family = max(target_per_family + 2, int(math.ceil(len(out) / family_count)) + 2)
        rebalance_attempts = 0
        max_attempts = max(24, len(out))
        while rebalance_attempts < max_attempts:
            rebalance_attempts += 1
            dominant_family, dominant_count = counts.most_common(1)[0]
            if dominant_count <= max_per_family:
                break
            underrepresented = [family for family in all_families if counts[family] < target_per_family]
            if not underrepresented:
                break
            target_family = underrepresented[rebalance_attempts % len(underrepresented)]
            replacement_batch = self._generate_random_candidates(
                count=2,
                generation=generation,
                template_registry=template_registry,
                strategy_generator=strategy_generator,
                rng=rng,
                source_type="random",
                family_filter={target_family},
            )
            replacement = None
            for candidate in replacement_batch:
                fp = self._stable_candidate_fingerprint(candidate)
                if fp in seen:
                    continue
                seen.add(fp)
                replacement = candidate
                break
            if replacement is None:
                continue
            drop_idx = self._index_for_family_replacement(out, counts, target_family)
            if drop_idx is None:
                continue
            old_family = out[drop_idx].config.family
            counts[old_family] = max(0, counts[old_family] - 1)
            out[drop_idx] = replacement
            counts[replacement.config.family] += 1
        return out

    def _index_for_family_replacement(
        self,
        candidates: list[CandidateStrategy],
        counts: Counter[str],
        target_family: str,
    ) -> int | None:
        ranked = [name for name, _ in counts.most_common() if name != target_family]
        if not ranked:
            return None
        dominant = ranked[0]
        for idx, candidate in enumerate(candidates):
            if candidate.config.family == dominant:
                return idx
        return None

    def _add_unique_candidates(
        self,
        target_population: list[CandidateStrategy],
        incoming: list[CandidateStrategy],
        seen_fingerprints: set[str],
        max_size: int,
    ) -> tuple[int, int]:
        added = 0
        duplicates = 0
        for candidate in incoming:
            if len(target_population) >= max_size:
                break
            fp = self._stable_candidate_fingerprint(candidate)
            if fp in seen_fingerprints:
                duplicates += 1
                continue
            seen_fingerprints.add(fp)
            target_population.append(candidate)
            added += 1
        return added, duplicates

    def _pick_parent_weighted(
        self,
        *,
        gene_pool: list[CandidateStrategy],
        rng: random.Random,
        exclude_strategy_id: str | None = None,
    ) -> CandidateStrategy:
        """Pick parent with rank-weighted bias toward stronger strategies."""

        if not gene_pool:
            raise ValueError("gene_pool cannot be empty")
        pool = [item for item in gene_pool if item.strategy_id != exclude_strategy_id] if exclude_strategy_id else list(gene_pool)
        if not pool:
            return gene_pool[rng.randrange(len(gene_pool))]
        size = len(pool)
        weights = [float((size - idx) ** 1.35 + 0.25) for idx in range(size)]
        index = rng.choices(range(size), weights=weights, k=1)[0]
        return pool[index]

    def _tag_candidate_source(self, candidate: CandidateStrategy, source_type: str) -> None:
        candidate.source_type = source_type
        candidate.config.metadata["source_type"] = source_type
        candidate.config.metadata["evolution_source"] = source_type

    def _population_diversity_report(self, *, population: list[CandidateStrategy]) -> dict[str, Any]:
        """Build compact diversity report for one generated population."""

        total = len(population)
        if total <= 0:
            return {
                "total": 0,
                "family_distribution": {},
                "template_distribution": {},
                "source_distribution": {},
                "parameter_spread": {},
                "unique_fingerprints": 0,
                "unique_rule_structures": 0,
                "semantic_groups": 0,
            }

        family_counts = dict(Counter(item.config.family for item in population))
        template_counts = dict(Counter(item.config.template_name for item in population))
        source_counts = dict(Counter(item.source_type for item in population))
        unique_fingerprints = len({self._stable_candidate_fingerprint(item) for item in population})
        unique_rule_structures = len({str(item.rule_structure_signature or "") for item in population})
        semantic_groups = len({str(item.semantic_signature or "") for item in population})

        param_values: dict[str, list[Any]] = {}
        for candidate in population:
            for key, value in dict(candidate.config.params).items():
                param_values.setdefault(str(key), []).append(value)

        parameter_spread: dict[str, dict[str, Any]] = {}
        for key in sorted(param_values.keys()):
            values = param_values[key]
            unique = sorted({str(item) for item in values})
            entry: dict[str, Any] = {
                "unique_count": len(unique),
                "unique_ratio": float(len(unique) / max(1, len(values))),
                "sample_values": unique[:8],
            }
            numeric = [float(item) for item in values if isinstance(item, (int, float)) and not isinstance(item, bool)]
            if numeric and len(numeric) == len(values):
                entry["min"] = min(numeric)
                entry["max"] = max(numeric)
                entry["span"] = max(numeric) - min(numeric)
            parameter_spread[key] = entry

        max_family_share = max(float(count / total) for count in family_counts.values()) if family_counts else 0.0
        return {
            "total": total,
            "family_distribution": {str(key): int(value) for key, value in sorted(family_counts.items(), key=lambda item: str(item[0]))},
            "template_distribution": {str(key): int(value) for key, value in sorted(template_counts.items(), key=lambda item: str(item[0]))},
            "source_distribution": {str(key): int(value) for key, value in sorted(source_counts.items(), key=lambda item: str(item[0]))},
            "parameter_spread": parameter_spread,
            "unique_fingerprints": unique_fingerprints,
            "unique_rule_structures": unique_rule_structures,
            "semantic_groups": semantic_groups,
            "max_family_share": max_family_share,
        }

    def _evolution_impact_report(
        self,
        *,
        evaluations: list[CandidateEvaluation],
        baseline_scores: dict[str, float],
        candidate_by_id: dict[str, CandidateStrategy],
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Summarize parent-child distance and mutation impact for one cycle."""

        distances: list[float] = []
        deltas: list[float] = []
        source_deltas: dict[str, list[float]] = {
            "mutation": [],
            "crossover": [],
            "novelty": [],
            "random": [],
        }
        compared = 0
        improved = 0
        for item in evaluations:
            candidate = item.candidate
            parent_ids = self._parent_ids(candidate)
            distance = self._finite(candidate.config.metadata.get("mutation_distance"), default=-1.0)
            if distance < 0.0 and parent_ids:
                parent = candidate_by_id.get(parent_ids[0])
                if parent is not None:
                    distance = self._param_distance(
                        left=candidate.config.params,
                        right=parent.config.params,
                    )
            if distance >= 0.0 and math.isfinite(distance):
                distances.append(distance)

            parent_scores = [baseline_scores[parent_id] for parent_id in parent_ids if parent_id in baseline_scores]
            if not parent_scores:
                continue
            compared += 1
            parent_ref = max(parent_scores)
            delta = float(item.net_pnl_pct - parent_ref)
            deltas.append(delta)
            bucket = self._source_bucket(candidate.source_type)
            source_deltas[bucket].append(delta)
            if delta > 0:
                improved += 1

        distance_summary = self._float_summary(distances, prefix="distance")
        impact_summary = self._float_summary(deltas, prefix="mutation_impact")
        impact_summary["compared_children"] = float(compared)
        impact_summary["improved_children"] = float(improved)
        impact_summary["improvement_rate"] = (improved / compared) if compared > 0 else 0.0
        impact_summary["mutation_mean_delta"] = self._safe_mean(source_deltas["mutation"])
        impact_summary["crossover_mean_delta"] = self._safe_mean(source_deltas["crossover"])
        impact_summary["novelty_mean_delta"] = self._safe_mean(source_deltas["novelty"])
        impact_summary["random_mean_delta"] = self._safe_mean(source_deltas["random"])
        return distance_summary, impact_summary

    def _parent_ids(self, candidate: CandidateStrategy) -> list[str]:
        """Resolve parent ids from candidate metadata."""

        out: list[str] = []
        if candidate.parent_id:
            out.append(str(candidate.parent_id))
        metadata = candidate.config.metadata or {}
        raw_parent = metadata.get("parent_id")
        if isinstance(raw_parent, str) and raw_parent and raw_parent not in out:
            out.append(raw_parent)
        raw_many = metadata.get("parent_ids")
        if isinstance(raw_many, list):
            for item in raw_many:
                text = str(item).strip()
                if text and text not in out:
                    out.append(text)
        return out

    def _param_distance(self, *, left: dict[str, Any], right: dict[str, Any]) -> float:
        """Compute normalized parameter distance between two configs."""

        keys = sorted(set(left.keys()) | set(right.keys()))
        if not keys:
            return 0.0
        deltas: list[float] = []
        for key in keys:
            a = left.get(key)
            b = right.get(key)
            if isinstance(a, bool) and isinstance(b, bool):
                deltas.append(0.0 if a == b else 1.0)
                continue
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                denom = max(1.0, abs(float(a)), abs(float(b)))
                deltas.append(abs(float(a) - float(b)) / denom)
                continue
            deltas.append(0.0 if a == b else 1.0)
        return float(sum(deltas) / len(deltas))

    def _source_bucket(self, source_type: str) -> str:
        """Map source type to stable evolution bucket."""

        text = str(source_type or "").lower()
        if "cross" in text:
            return "crossover"
        if "novel" in text:
            return "novelty"
        if "mut" in text:
            return "mutation"
        return "random"

    def _float_summary(self, values: list[float], *, prefix: str) -> dict[str, float]:
        """Build simple float summary with robust defaults."""

        if not values:
            return {
                f"{prefix}_count": 0.0,
                f"{prefix}_mean": 0.0,
                f"{prefix}_min": 0.0,
                f"{prefix}_max": 0.0,
                f"{prefix}_p50": 0.0,
                f"{prefix}_p90": 0.0,
            }
        ordered = sorted(float(item) for item in values)
        return {
            f"{prefix}_count": float(len(ordered)),
            f"{prefix}_mean": float(sum(ordered) / len(ordered)),
            f"{prefix}_min": float(ordered[0]),
            f"{prefix}_max": float(ordered[-1]),
            f"{prefix}_p50": float(self._quantile(ordered, 0.50)),
            f"{prefix}_p90": float(self._quantile(ordered, 0.90)),
        }

    def _quantile(self, ordered_values: list[float], q: float) -> float:
        """Compute linear-interpolated quantile for pre-sorted values."""

        if not ordered_values:
            return 0.0
        if len(ordered_values) == 1:
            return float(ordered_values[0])
        p = max(0.0, min(1.0, float(q))) * (len(ordered_values) - 1)
        lo = int(math.floor(p))
        hi = int(math.ceil(p))
        if lo == hi:
            return float(ordered_values[lo])
        alpha = p - lo
        return float((ordered_values[lo] * (1.0 - alpha)) + (ordered_values[hi] * alpha))

    def _safe_mean(self, values: list[float]) -> float:
        """Return safe mean for float list."""

        if not values:
            return 0.0
        return float(sum(values) / len(values))

    def _ruleset_text(self, ruleset: Any) -> str:
        if ruleset is None or not getattr(ruleset, "conditions", None):
            return "no optional filters"
        logic = str(getattr(ruleset, "logic", "all")).upper()
        parts: list[str] = []
        for condition in ruleset.conditions:
            tail = f" (lookback={condition.lookback})" if int(condition.lookback) > 0 else ""
            parts.append(f"{condition.left} {condition.operator} {condition.right}{tail}")
        return f"{logic}: " + " | ".join(parts)

    def _exit_rule_text(self, exit_rule: Any) -> str:
        if exit_rule is None:
            return "none"
        params = getattr(exit_rule, "params", {}) or {}
        if not params:
            return str(getattr(exit_rule, "rule_type", "unknown"))
        text = ", ".join(f"{key}={value}" for key, value in sorted(params.items()))
        return f"{getattr(exit_rule, 'rule_type', 'unknown')} ({text})"

    def _set_stage(
        self,
        *,
        state: DashboardJobState,
        stage: str,
        progress: float | None = None,
        total_runs: int | None = None,
        completed_runs: int | None = None,
        message: str | None = None,
    ) -> None:
        with state.lock:
            state.current_stage = stage
            state.last_stage_update = utc_now()
            if progress is not None:
                state.cycle_progress = max(0.0, min(1.0, float(progress)))
            if total_runs is not None:
                state.cycle_total_runs = max(0, int(total_runs))
            if completed_runs is not None:
                completed = max(0, int(completed_runs))
                if state.cycle_total_runs > 0:
                    completed = min(completed, state.cycle_total_runs)
                state.cycle_completed_runs = completed
            if message:
                state.add_message(message)
        self._emit_terminal_progress(state=state, message=message)

    def _emit_terminal_progress(self, *, state: DashboardJobState, message: str | None = None) -> None:
        with state.lock:
            stage = state.current_stage
            progress_pct = max(0.0, min(100.0, state.cycle_progress * 100.0))
            should_log = bool(message) or stage != state.last_terminal_stage or abs(progress_pct - state.last_terminal_progress_pct) >= 1.0
            if not should_log:
                return
            state.last_terminal_stage = stage
            state.last_terminal_progress_pct = progress_pct
            fold_id = state.current_fold_id or "-"
            strategy_id = state.current_strategy_id or "-"
            completed = int(state.cycle_completed_runs)
            total = int(state.cycle_total_runs)

        self._logger.info(
            "Dashboard progress | job_id=%s stage=%s progress=%.1f%% runs=%s/%s fold=%s strategy=%s",
            state.job_id,
            stage,
            progress_pct,
            completed,
            total,
            fold_id,
            strategy_id,
        )

    def _sleep_with_stop(self, *, stop_event: threading.Event, seconds: float) -> None:
        remaining = max(0.0, float(seconds))
        while remaining > 0 and not stop_event.is_set():
            step = min(0.2, remaining)
            time.sleep(step)
            remaining -= step

    def _metric_value(self, row: StrategyTableRow) -> float:
        return self._finite(row.net_profit, default=self._finite(row.final_score, default=0.0))

    def _stable_candidate_fingerprint(self, candidate: CandidateStrategy) -> str:
        fingerprint = str(candidate.fingerprint() or "").strip()
        if fingerprint:
            return fingerprint
        return fingerprint_payload(
            {
                "id": candidate.strategy_id,
                "family": candidate.config.family,
                "template": candidate.config.template_name,
                "params": dict(candidate.config.params),
            }
        )

    def _finite(self, value: Any, *, default: float = 0.0) -> float:
        try:
            casted = float(value)
        except (TypeError, ValueError):
            return float(default)
        if not math.isfinite(casted):
            return float(default)
        return casted

    def _clamped_int(self, value: Any, default: int, minimum: int, maximum: int) -> int:
        try:
            casted = int(round(float(value)))
        except (TypeError, ValueError):
            casted = int(default)
        return max(minimum, min(maximum, casted))

    def _clamped_float(self, value: Any, default: float, minimum: float, maximum: float) -> float:
        casted = self._finite(value, default=default)
        return max(minimum, min(maximum, casted))

    def _default_catalog_roots(self) -> list[Path]:
        roots = [Path("data"), Path.cwd() / "data"]
        out: list[Path] = []
        seen: set[str] = set()
        for root in roots:
            normalized = str(root.resolve())
            if normalized in seen:
                continue
            seen.add(normalized)
            out.append(root)
        return out

    # ------------------------------------------------------------------
    # Compatibility helpers retained for legacy tests/internal callers.
    # ------------------------------------------------------------------

    def _leaderboard_eligibility(
        self,
        *,
        row: StrategyTableRow,
        min_leaderboard_trades: int,
        min_final_score: float,
        min_profit_factor: float = 0.0,
        min_sample_quality: float = 0.0,
        min_expectancy: float = 0.0,
        min_pass_ratio: float = 0.0,
        min_consistency_score: float = 0.0,
    ) -> tuple[bool, str]:
        _ = (min_profit_factor, min_sample_quality, min_expectancy, min_pass_ratio, min_consistency_score)
        if row.total_trades < int(min_leaderboard_trades):
            return False, "zero_or_low_trades"
        metrics = [row.net_profit, row.final_score, row.profit_factor, row.win_rate, row.max_drawdown, row.expectancy]
        if any(not math.isfinite(float(item)) for item in metrics):
            return False, "invalid_metrics"
        if self._metric_value(row) < float(min_final_score):
            return False, "low_final_score"
        return True, "ok"

    def _generate_initial_population(
        self,
        *,
        pipeline: Any,
        template_registry: Any,
        runtime_config: Any,
        generation: int,
    ) -> list[CandidateStrategy]:
        max_candidates = max(1, int(getattr(runtime_config.strategy_generation, "max_candidates", 12)))
        seed = int(getattr(runtime_config.strategy_generation, "random_state", 42)) + (max(0, int(generation)) * 9973)
        templates = list(template_registry.list_templates())
        if not templates:
            return []
        template = template_registry.get(templates[0])
        result = pipeline.strategy_generator.generate_with_stats(
            template=template,
            parameter_space=template.params,
            generation=generation,
            max_candidates=max_candidates,
            random_state=seed,
        )
        return list(result.candidate_strategies)

    def _filter_tested_candidates(
        self,
        *,
        candidates: list[CandidateStrategy],
        tested_fingerprints: set[str],
    ) -> tuple[list[CandidateStrategy], int]:
        out: list[CandidateStrategy] = []
        skipped = 0
        for candidate in candidates:
            fp = self._stable_candidate_fingerprint(candidate)
            if fp in tested_fingerprints:
                skipped += 1
                continue
            out.append(candidate)
        return out, skipped

    def _fallback_mode_for_empty_streak(self, empty_streak: int) -> str:
        if empty_streak <= 0:
            return "normal"
        if empty_streak == 1:
            return "boost_novelty"
        if empty_streak == 2:
            return "broad_exploration"
        return "fingerprint_audit"

    def _resolve_cycle_research_plan(
        self,
        *,
        runtime_config: Any,
        fallback_mode: str,
        empty_streak: int,
        current_population: list[CandidateStrategy],
    ) -> CycleResearchPlan:
        max_candidates = max(1, int(getattr(runtime_config.strategy_generation, "max_candidates", TARGET_POPULATION_SIZE)))
        exploration = self._finite(getattr(runtime_config.strategy_generation, "exploration_ratio", RANDOM_RATIO), default=RANDOM_RATIO)
        mutation = self._finite(getattr(runtime_config.strategy_generation, "mutation_ratio", MUTATION_RATIO), default=MUTATION_RATIO)
        crossover = self._finite(getattr(runtime_config.strategy_generation, "crossover_ratio", CROSSOVER_RATIO), default=CROSSOVER_RATIO)
        novelty = self._finite(getattr(runtime_config.strategy_generation, "novelty_ratio", NOVELTY_RATIO), default=NOVELTY_RATIO)

        if fallback_mode == "boost_novelty":
            novelty = max(novelty, 0.20)
            exploration = max(exploration, 0.22)
        elif fallback_mode == "broad_exploration":
            exploration = max(exploration, 0.35)
            novelty = max(novelty, 0.20)
        elif fallback_mode == "exploit_elites":
            mutation = max(mutation, 0.48)
            crossover = max(crossover, 0.34)
            exploration = min(exploration, 0.10)
            novelty = max(0.08, min(novelty, 0.12))
        elif fallback_mode == "fingerprint_audit":
            exploration = max(exploration, 0.45)
            novelty = max(novelty, 0.25)
            mutation = min(mutation, 0.20)
            crossover = min(crossover, 0.10)

        ratios = [max(0.0, mutation), max(0.0, crossover), max(0.0, exploration), max(0.0, novelty)]
        total = sum(ratios) or 1.0
        mutation, crossover, exploration, novelty = [item / total for item in ratios]
        fresh_target = int(round(max_candidates * exploration))
        evolved_target = max(0, max_candidates - fresh_target)
        if fallback_mode == "broad_exploration":
            fresh_target = max(fresh_target, max(4, int(round(max_candidates * 0.35))))

        exploration_passes = 2 if fallback_mode == "broad_exploration" else 1
        if fallback_mode == "fingerprint_audit" or empty_streak >= 3:
            exploration_passes = 3
        _ = current_population
        return CycleResearchPlan(
            fallback_mode=fallback_mode,
            exploration_ratio=exploration,
            mutation_ratio=mutation,
            crossover_ratio=crossover,
            novelty_ratio=novelty,
            fresh_target=fresh_target,
            evolved_target=evolved_target,
            exploration_passes=exploration_passes,
        )

    def _apply_semantic_row_pruning(
        self,
        *,
        rows: list[StrategyTableRow],
        semantic_signatures: dict[str, str],
        max_per_group: int,
        distance_threshold: float,
    ) -> tuple[list[StrategyTableRow], int]:
        if max_per_group <= 0:
            return [], len(rows)
        grouped: dict[str, list[StrategyTableRow]] = {}
        for row in rows:
            grouped.setdefault(semantic_signatures.get(row.strategy_id, row.strategy_id), []).append(row)

        kept: list[StrategyTableRow] = []
        removed = 0
        for group_rows in grouped.values():
            ordered = sorted(group_rows, key=lambda row: self._metric_value(row), reverse=True)
            selected: list[StrategyTableRow] = []
            for row in ordered:
                if len(selected) >= max_per_group:
                    removed += 1
                    continue
                if any(self._row_distance(row, item) < distance_threshold for item in selected):
                    removed += 1
                    continue
                selected.append(row)
            kept.extend(selected)
        kept.sort(key=lambda row: self._metric_value(row), reverse=True)
        return kept, removed

    def _apply_leaderboard_group_caps(
        self,
        *,
        rows: list[StrategyTableRow],
        max_per_template: int,
        max_per_family: int,
    ) -> tuple[list[StrategyTableRow], dict[str, int]]:
        ordered = sorted(rows, key=lambda row: self._metric_value(row), reverse=True)
        template_counts: Counter[str] = Counter()
        family_counts: Counter[str] = Counter()
        discards = {"template_cap": 0, "family_cap": 0}
        kept: list[StrategyTableRow] = []
        for row in ordered:
            template = row.template_name or ""
            family = row.family or ""
            if max_per_template > 0 and template_counts[template] >= max_per_template:
                discards["template_cap"] += 1
                continue
            if max_per_family > 0 and family_counts[family] >= max_per_family:
                discards["family_cap"] += 1
                continue
            kept.append(row)
            template_counts[template] += 1
            family_counts[family] += 1
        return kept, discards

    def _row_distance(self, left: StrategyTableRow, right: StrategyTableRow) -> float:
        terms = [
            abs(self._metric_value(left) - self._metric_value(right)),
            abs(self._finite(left.win_rate, default=0.0) - self._finite(right.win_rate, default=0.0)),
            abs(self._finite(left.profit_factor, default=0.0) - self._finite(right.profit_factor, default=0.0)),
            abs(self._finite(left.max_drawdown, default=0.0) - self._finite(right.max_drawdown, default=0.0)),
            abs(float(left.total_trades) - float(right.total_trades)) / max(1.0, float(max(left.total_trades, right.total_trades))),
        ]
        return float(sum(terms) / len(terms))
