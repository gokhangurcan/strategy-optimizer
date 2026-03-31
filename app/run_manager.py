"""Optimization run manager for dataset-driven local research workflows."""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from statistics import mean
from typing import Any

from app.container import AppContainer
from app.data_catalog import DataCatalogService
from app.exceptions import DataLayerError
from app.logger import get_logger
from app.models import OptimizationRunConfig, OptimizationRunStatus
from app.state import GenerationRuntimeState, OptimizationRunState, RunStateRegistry, StrategyRunArtifact
from app.utils import generate_id, parse_datetime, utc_now
from backtest.models import BacktestResult
from evaluation.models import EvaluationResult
from features.schemas import FeatureBuildConfig
from indicators import IndicatorSpec
from price_action import PriceActionEventSpec
from storage.models import StrategyResultRecord
from strategies import CandidateStrategy, StrategyTemplateRegistry


@dataclass(slots=True)
class OptimizationRunManager:
    """Start and track optimizer runs for selected datasets."""

    base_config_path: str = "configs/base.yaml"
    override_config_path: str | None = None
    data_catalog: DataCatalogService | None = None
    state_registry: RunStateRegistry = field(default_factory=RunStateRegistry)
    template_registry: StrategyTemplateRegistry = field(default_factory=StrategyTemplateRegistry)
    default_background: bool = False
    _logger: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize logger and lazy data catalog when needed."""

        self._logger = get_logger("run_manager")

    def start_run(
        self,
        *,
        symbol: str,
        timeframe: str,
        run_config: OptimizationRunConfig | None = None,
        background: bool | None = None,
    ) -> OptimizationRunStatus:
        """Start one optimizer run for selected dataset."""

        config = run_config or OptimizationRunConfig()
        catalog = self._resolve_catalog()
        dataset = catalog.get_dataset(symbol=symbol, timeframe=timeframe)

        run_id = generate_id("run")
        status = OptimizationRunStatus(
            run_id=run_id,
            symbol=dataset.symbol,
            timeframe=dataset.timeframe,
            start_time=utc_now(),
            current_stage="queued",
            status="idle",
            message=f"Run queued for {dataset.symbol} {dataset.timeframe}.",
        )
        state = OptimizationRunState(
            status=status,
            dataset=dataset,
            config=config,
        )
        self.state_registry.add(state)

        run_in_background = self.default_background if background is None else bool(background)
        if run_in_background:
            worker = threading.Thread(
                target=self._execute_run,
                args=(run_id,),
                daemon=True,
                name=f"optimizer-{run_id}",
            )
            state.worker = worker
            worker.start()
        else:
            self._execute_run(run_id)
        return self.get_run_status(run_id)

    def run_sync(
        self,
        *,
        symbol: str,
        timeframe: str,
        run_config: OptimizationRunConfig | None = None,
    ) -> OptimizationRunStatus:
        """Convenience wrapper for synchronous execution."""

        return self.start_run(
            symbol=symbol,
            timeframe=timeframe,
            run_config=run_config,
            background=False,
        )

    def wait_for_completion(
        self,
        run_id: str,
        *,
        poll_interval_seconds: float = 0.5,
        timeout_seconds: float | None = None,
    ) -> OptimizationRunStatus:
        """Poll run status until terminal state."""

        started = time.monotonic()
        while True:
            status = self.get_run_status(run_id)
            if status.status in {"completed", "failed"}:
                return status
            if timeout_seconds is not None and time.monotonic() - started >= timeout_seconds:
                return status
            time.sleep(max(0.05, poll_interval_seconds))

    def get_run_status(self, run_id: str) -> OptimizationRunStatus:
        """Return run status snapshot."""

        run = self.state_registry.get(run_id)
        if run is None:
            raise DataLayerError(f"Run not found: {run_id}")
        return run.snapshot_status()

    def get_run_state(self, run_id: str) -> OptimizationRunState | None:
        """Return mutable run state (for internal service composition)."""

        return self.state_registry.get(run_id)

    def list_run_states(self) -> list[OptimizationRunState]:
        """Return all run states sorted by recency."""

        return self.state_registry.list()

    def _execute_run(self, run_id: str) -> None:
        """Run one full optimization job."""

        state = self.state_registry.get(run_id)
        if state is None:
            return

        try:
            state.set_stage("initializing", "Initializing container and runtime config.")
            container = AppContainer.from_config_files(
                base_config_path=self.base_config_path,
                override_config_path=self.override_config_path,
            )
            self._apply_run_overrides(container=container, state=state)
            pipeline = container.build_pipeline()

            asof_timestamp = (
                utc_now()
                if state.config.asof_timestamp is None
                else parse_datetime(state.config.asof_timestamp, default_tz="UTC")
            )

            state.set_stage("data_prepare", "Loading, cleaning and validating selected dataset.")
            prepared = pipeline.data_service.load_clean_validate(
                symbol=state.status.symbol,
                timeframe=state.status.timeframe,
                start=None,
                end=asof_timestamp,
            )
            with state.lock:
                state.prepared_data = prepared
                state.cleaned_frame = prepared.cleaned_frame.copy()

            state.set_stage("segmentation", "Building walk-forward slices.")
            walk_cfg = container.runtime_config.walkforward
            slices = pipeline.data_service.build_walkforward_slices(
                frame=prepared.cleaned_frame,
                train_bars=walk_cfg.train_bars,
                test_bars=walk_cfg.test_bars,
                step_bars=walk_cfg.step_bars,
                folds=walk_cfg.folds,
            )
            if not slices:
                raise RuntimeError("No walk-forward slices generated for selected dataset.")
            with state.lock:
                state.data_slices = slices

            state.set_stage("feature_build", "Building unified feature table.")
            feature_table = pipeline.feature_service.build_from_config(
                frame=prepared.cleaned_frame,
                config=self._build_feature_config(container=container, state=state),
                asof_timestamp=asof_timestamp,
            )
            with state.lock:
                state.feature_table = feature_table

            state.set_stage("generation", "Generating initial candidate population.")
            population = self._generate_initial_population(
                pipeline=pipeline,
                container=container,
                generation=0,
            )
            if not population:
                raise RuntimeError("Initial candidate population is empty.")
            with state.lock:
                state.current_population = population

            max_generations = max(1, int(state.config.max_generations))
            tested_total = 0
            best_so_far = 0.0

            for generation in range(max_generations):
                with state.lock:
                    current_population = list(state.current_population)
                if not current_population:
                    state.add_message(f"Generation {generation}: no candidates left, stopping early.")
                    break

                generation_state = GenerationRuntimeState(run_id=run_id, generation=generation)
                with state.lock:
                    state.generations[generation] = generation_state
                state.set_stage(
                    "backtest",
                    f"Generation {generation}: backtesting {len(current_population)} strategies.",
                )

                candidate_by_id = {item.strategy_id: item for item in current_population}
                backtests = self._run_backtests(
                    pipeline=pipeline,
                    candidates=current_population,
                    data_slices=slices,
                    feature_table=feature_table,
                    asof_timestamp=asof_timestamp,
                )
                if not backtests:
                    raise RuntimeError(f"Generation {generation} produced no backtest results.")

                state.set_stage(
                    "evaluation",
                    f"Generation {generation}: evaluating {len(backtests)} backtest runs.",
                )
                evaluations = [
                    pipeline.evaluation_service.evaluate_result(
                        result=result,
                        asof_timestamp=result.asof_timestamp,
                        fold_id=result.fold_id,
                    )
                    for result in backtests
                ]

                grouped_backtests = self._group_backtests(backtests)
                grouped_evaluations = self._group_evaluations(evaluations)
                tested_total += len(current_population)

                state.set_stage(
                    "selection",
                    f"Generation {generation}: selecting survivors and elites.",
                )
                selection = pipeline.evolution_service.select_from_evaluations(
                    evaluations=evaluations,
                    generation=generation,
                    top_n=max(1, min(len(candidate_by_id), container.runtime_config.strategy_generation.max_candidates)),
                    elite_n=min(10, max(1, len(candidate_by_id))),
                    candidates_by_id=candidate_by_id,
                    diversity_enabled=True,
                    max_per_family=3,
                    similarity_dedup_enabled=True,
                )

                regime_result = pipeline.regime_service.detect_historical(
                    frame=feature_table.frame,
                    asof_timestamp=asof_timestamp,
                )
                score_map = self._strategy_score_map(grouped_evaluations)
                compatibility = pipeline.regime_service.analyze_compatibility(
                    strategy_scores=score_map,
                    labels=regime_result.bar_labels,
                    asof_timestamp=asof_timestamp,
                )
                compatibility_map = {
                    item.strategy_id: float(item.score)
                    for item in compatibility
                }

                active_pool = pipeline.adaptation_service.build_active_pool_detailed(
                    selection_result=selection,
                    evaluation_history=[
                        item.to_strategy_result(generation=generation)
                        for item in evaluations
                    ],
                    current_regime=regime_result.current_summary,
                    asof_timestamp=asof_timestamp,
                    compatibility=compatibility,
                )
                rank_map = {
                    item.strategy_id: float(item.ranking_score)
                    for item in active_pool.all_strategies
                }
                status_map = {
                    item.strategy_id: str(item.status)
                    for item in active_pool.all_strategies
                }

                state.set_stage(
                    "persist",
                    f"Generation {generation}: persisting evaluation records.",
                )
                self._persist_evaluations(
                    pipeline=pipeline,
                    evaluations=evaluations,
                    generation=generation,
                    state=state,
                    candidate_by_id=candidate_by_id,
                    status_map=status_map,
                    rank_map=rank_map,
                    compatibility_map=compatibility_map,
                )

                with state.lock:
                    state.latest_compatibility = compatibility_map
                    state.latest_regime = (
                        ""
                        if regime_result.current_summary is None
                        else regime_result.current_summary.dominant_regime
                    )

                strategy_ids = sorted(grouped_evaluations.keys())
                generation_best = max(score_map.values(), default=0.0)
                best_so_far = max(best_so_far, generation_best)
                with state.lock:
                    for strategy_id in strategy_ids:
                        candidate = candidate_by_id.get(strategy_id)
                        if candidate is None:
                            continue
                        artifact = state.strategy_artifacts.get(strategy_id)
                        if artifact is None:
                            artifact = StrategyRunArtifact(
                                run_id=run_id,
                                symbol=state.status.symbol,
                                timeframe=state.status.timeframe,
                                strategy=candidate,
                                generation=generation,
                            )
                            state.strategy_artifacts[strategy_id] = artifact
                        artifact.generation = generation
                        artifact.backtests = list(grouped_backtests.get(strategy_id, []))
                        artifact.evaluations = list(grouped_evaluations.get(strategy_id, []))
                        artifact.regime_fit_score = compatibility_map.get(strategy_id)
                        artifact.ranking_score = rank_map.get(strategy_id)
                        artifact.status = status_map.get(strategy_id, "candidate")
                        artifact.selection_tags = self._selection_tags(
                            strategy_id=strategy_id,
                            elite_ids=selection.elite_ids,
                            survivor_ids=selection.survivor_ids,
                        )
                        artifact.last_updated = utc_now()

                    generation_state.completed_at = utc_now()
                    generation_state.tested_strategy_count = len(current_population)
                    generation_state.best_score = float(generation_best)
                    generation_state.strategy_ids = strategy_ids
                    generation_state.elite_ids = list(selection.elite_ids)
                    generation_state.survivor_ids = list(selection.survivor_ids)
                    generation_state.current_regime = state.latest_regime
                    generation_state.message = f"Generation {generation} completed."

                    state.status.current_generation = generation
                    state.status.tested_strategy_count = tested_total
                    state.status.best_score_so_far = float(best_so_far)
                    state.status.last_updated = utc_now()
                    state.current_population = list(current_population)

                state.add_message(
                    f"Generation {generation} done: strategies={len(current_population)} "
                    f"best_score={generation_best:.6f} regime={state.latest_regime or 'n/a'}"
                )

                if generation + 1 >= max_generations:
                    break

                state.set_stage(
                    "evolution",
                    f"Generation {generation}: evolving next population.",
                )
                evolution = pipeline.evolution_service.evolve_with_summary(
                    elite_candidates=[
                        candidate_by_id[item]
                        for item in selection.elite_ids
                        if item in candidate_by_id
                    ],
                    survivor_candidates=[
                        candidate_by_id[item]
                        for item in selection.survivor_ids
                        if item in candidate_by_id
                    ],
                    population_size=container.runtime_config.strategy_generation.max_candidates,
                    generation=generation + 1,
                    random_state=container.runtime_config.strategy_generation.random_state + generation,
                )
                next_population = self._deduplicate_population(evolution.population)
                with state.lock:
                    state.current_population = next_population

            state.set_completed("Run completed successfully.")
        except Exception as exc:
            self._logger.exception("Run failed | run_id=%s error=%s", run_id, exc)
            state.set_failed(str(exc))

    def _resolve_catalog(self) -> DataCatalogService:
        """Resolve catalog instance from constructor or runtime config."""

        if self.data_catalog is not None:
            return self.data_catalog
        container = AppContainer.from_config_files(
            base_config_path=self.base_config_path,
            override_config_path=self.override_config_path,
        )
        self.data_catalog = DataCatalogService(root_dir=container.runtime_config.data.root_dir)
        return self.data_catalog

    def _apply_run_overrides(self, *, container: AppContainer, state: OptimizationRunState) -> None:
        """Apply dataset and run-level overrides onto runtime config."""

        runtime = container.runtime_config
        runtime.data.source_path = state.dataset.file_path
        runtime.data.source_type = state.dataset.file_type
        runtime.data.symbol = state.dataset.symbol
        runtime.data.timeframe = state.dataset.timeframe

        if state.config.max_candidates is not None and state.config.max_candidates > 0:
            runtime.strategy_generation.max_candidates = int(state.config.max_candidates)
        if state.config.train_bars is not None and state.config.train_bars > 0:
            runtime.walkforward.train_bars = int(state.config.train_bars)
        if state.config.test_bars is not None and state.config.test_bars > 0:
            runtime.walkforward.test_bars = int(state.config.test_bars)
        if state.config.step_bars is not None and state.config.step_bars > 0:
            runtime.walkforward.step_bars = int(state.config.step_bars)
        if state.config.folds is not None and state.config.folds > 0:
            runtime.walkforward.folds = int(state.config.folds)

    def _resolve_templates(self, *, container: AppContainer) -> list[Any]:
        """Resolve templates requested by config with safe fallback."""

        requested = [item.lower() for item in container.runtime_config.strategy_generation.families]
        if not requested:
            requested = ["trend_continuation"]

        templates: list[Any] = []
        seen: set[str] = set()
        for name in self.template_registry.list_templates():
            template = self.template_registry.get(name)
            template_name = template.template_name.lower()
            family = template.family.lower()
            matched = any(
                (
                    req == template_name,
                    req == family,
                    template_name.startswith(req),
                    family.startswith(req),
                )
                for req in requested
            )
            if not matched or template.template_name in seen:
                continue
            seen.add(template.template_name)
            templates.append(template)
        if templates:
            return templates

        fallback_names = self.template_registry.list_templates()
        return [self.template_registry.get(fallback_names[0])] if fallback_names else []

    def _generate_initial_population(
        self,
        *,
        pipeline: Any,
        container: AppContainer,
        generation: int,
    ) -> list[CandidateStrategy]:
        """Generate initial candidate strategies from requested templates."""

        templates = self._resolve_templates(container=container)
        if not templates:
            return []

        max_total = max(1, int(container.runtime_config.strategy_generation.max_candidates))
        random_state = int(container.runtime_config.strategy_generation.random_state)

        candidates: list[CandidateStrategy] = []
        remaining = max_total
        for index, template in enumerate(templates):
            slots_left = max(1, len(templates) - index)
            per_template = max(1, remaining // slots_left)
            result = pipeline.strategy_generator.generate_with_stats(
                template=template,
                parameter_space=template.params,
                generation=generation,
                max_candidates=per_template,
                random_state=random_state + index,
            )
            candidates.extend(result.candidate_strategies)
            remaining = max(0, max_total - len(candidates))

        return self._deduplicate_population(candidates)[:max_total]

    def _run_backtests(
        self,
        *,
        pipeline: Any,
        candidates: list[CandidateStrategy],
        data_slices: list[Any],
        feature_table: Any,
        asof_timestamp: datetime,
    ) -> list[BacktestResult]:
        """Run deterministic batch backtests for all folds/candidates."""

        out: list[BacktestResult] = []
        for data_slice in sorted(data_slices, key=lambda item: item.fold_id):
            fold_asof = getattr(data_slice.metadata, "test_end_ts", data_slice.end_ts)
            if fold_asof > asof_timestamp:
                fold_asof = asof_timestamp
            for candidate in sorted(candidates, key=lambda item: item.strategy_id):
                out.append(
                    pipeline.backtest_engine.run(
                        strategy=candidate,
                        feature_table=feature_table,
                        data_slice=data_slice,
                        asof_timestamp=fold_asof,
                    )
                )
        return out

    def _persist_evaluations(
        self,
        *,
        pipeline: Any,
        evaluations: list[EvaluationResult],
        generation: int,
        state: OptimizationRunState,
        candidate_by_id: dict[str, CandidateStrategy],
        status_map: dict[str, str],
        rank_map: dict[str, float],
        compatibility_map: dict[str, float],
    ) -> None:
        """Persist evaluation outputs to configured result store."""

        for evaluation in evaluations:
            candidate = candidate_by_id.get(evaluation.strategy_id)
            family = "" if candidate is None else candidate.config.family
            template_name = "" if candidate is None else candidate.config.template_name
            pipeline.result_store.save_record(
                StrategyResultRecord(
                    strategy_id=evaluation.strategy_id,
                    generation=generation,
                    fold_id=evaluation.fold_id,
                    asof_timestamp=evaluation.asof_timestamp,
                    metrics={
                        key: float(value)
                        for key, value in evaluation.metrics.as_dict().items()
                        if isinstance(value, (int, float))
                    },
                    final_score=float(evaluation.score_card.final_score),
                    payload={
                        "run_id": state.status.run_id,
                        "symbol": state.status.symbol,
                        "timeframe": state.status.timeframe,
                        "family": family,
                        "template_name": template_name,
                        "passed_quality_filters": evaluation.quality_filter.passed,
                        "quality_reasons": list(evaluation.quality_filter.reasons),
                        "component_scores": dict(evaluation.score_card.component_scores),
                        "ranking_score": rank_map.get(evaluation.strategy_id),
                        "strategy_status": status_map.get(evaluation.strategy_id),
                        "regime_fit_score": compatibility_map.get(evaluation.strategy_id),
                    },
                )
            )

    def _resolve_indicator_names(self, *, container: AppContainer, state: OptimizationRunState) -> list[str]:
        """Resolve indicator list from run config with config fallback."""

        if state.config.indicator_names:
            return list(state.config.indicator_names)
        if container.runtime_config.features.indicators:
            return list(container.runtime_config.features.indicators)
        return ["ema", "rsi", "atr", "bollinger"]

    def _resolve_event_names(self, *, container: AppContainer, state: OptimizationRunState) -> list[str]:
        """Resolve price action list from run config with config fallback."""

        if state.config.event_names:
            return list(state.config.event_names)
        if container.runtime_config.features.events:
            return list(container.runtime_config.features.events)
        return ["swings", "structure", "bias"]

    def _build_feature_config(self, *, container: AppContainer, state: OptimizationRunState) -> FeatureBuildConfig:
        """Build feature config with template-compatible baseline columns."""

        indicator_specs: list[IndicatorSpec] = [
            IndicatorSpec(name="ema", params={"lengths": [12, 20, 34, 50, 89]}),
            IndicatorSpec(name="rsi", params={"lengths": [14, 21]}),
            IndicatorSpec(name="atr", params={"lengths": [14, 21]}),
            IndicatorSpec(name="bollinger", params={"lengths": [20, 30], "std_multipliers": [2.0, 2.5]}),
        ]
        event_specs: list[PriceActionEventSpec] = [
            PriceActionEventSpec(name="swings", params={"pivot_strength": 3}),
            PriceActionEventSpec(name="structure", params={"pivot_strength": 3, "break_mode": "close"}),
            PriceActionEventSpec(name="bias", params={"pivot_strength": 3, "break_mode": "close"}),
            PriceActionEventSpec(name="liquidity", params={"pivot_strength": 3, "tolerance": 0.001}),
            PriceActionEventSpec(name="fvg", params={"min_gap": 0.0, "min_gap_ratio": 0.0}),
        ]

        for name in self._resolve_indicator_names(container=container, state=state):
            if not any(spec.name == name for spec in indicator_specs):
                indicator_specs.append(IndicatorSpec(name=name))
        for name in self._resolve_event_names(container=container, state=state):
            if not any(spec.name == name for spec in event_specs):
                event_specs.append(PriceActionEventSpec(name=name))

        return FeatureBuildConfig(
            indicator_specs=indicator_specs,
            price_action_specs=event_specs,
            include_base_columns=True,
            symbol=state.status.symbol,
            timeframe=state.status.timeframe,
            tags=["run_manager"],
        )

    def _deduplicate_population(self, population: list[CandidateStrategy]) -> list[CandidateStrategy]:
        """Remove duplicate strategy fingerprints."""

        unique: list[CandidateStrategy] = []
        seen: set[str] = set()
        for candidate in sorted(population, key=lambda item: item.strategy_id):
            fingerprint = candidate.fingerprint()
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            unique.append(candidate)
        return unique

    def _group_backtests(self, results: list[BacktestResult]) -> dict[str, list[BacktestResult]]:
        """Group backtest results by strategy id."""

        grouped: dict[str, list[BacktestResult]] = defaultdict(list)
        for item in results:
            grouped[item.strategy_id].append(item)
        return grouped

    def _group_evaluations(self, results: list[EvaluationResult]) -> dict[str, list[EvaluationResult]]:
        """Group evaluation results by strategy id."""

        grouped: dict[str, list[EvaluationResult]] = defaultdict(list)
        for item in results:
            grouped[item.strategy_id].append(item)
        return grouped

    def _strategy_score_map(self, grouped: dict[str, list[EvaluationResult]]) -> dict[str, float]:
        """Aggregate final score per strategy."""

        out: dict[str, float] = {}
        for strategy_id, values in grouped.items():
            scores = [float(item.score_card.final_score) for item in values]
            out[strategy_id] = float(mean(scores)) if scores else 0.0
        return out

    def _selection_tags(
        self,
        *,
        strategy_id: str,
        elite_ids: list[str],
        survivor_ids: list[str],
    ) -> list[str]:
        """Build simple selection tags for explainability."""

        tags: list[str] = []
        if strategy_id in elite_ids:
            tags.append("elite")
        if strategy_id in survivor_ids:
            tags.append("survivor")
        if not tags:
            tags.append("candidate")
        return tags
