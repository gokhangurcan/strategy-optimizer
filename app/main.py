"""End-to-end orchestration for strategy optimizer workflows."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from adaptation.models import ActivePoolResult, ContinuousEvaluationResult
from app.config import RuntimeConfig
from app.container import AppContainer
from app.logger import configure_logging, get_logger
from app.utils import parse_datetime
from backtest.models import BacktestResult
from data.models import DataPreparationResult, DataSlice
from evaluation.models import EvaluationResult
from features.models import FeatureTable
from regime.models import RegimeCompatibility, RegimeDetectionResult
from storage.models import StrategyResultRecord
from strategies import CandidateStrategy, StrategyGenerationResult, StrategyTemplateRegistry


@dataclass(slots=True)
class PipelineRunState:
    """Mutable orchestration state shared across stage executions."""

    asof_timestamp: datetime
    prepared_data: DataPreparationResult | None = None
    data_slices: list[DataSlice] = field(default_factory=list)
    feature_table: FeatureTable | None = None
    generation_results: list[StrategyGenerationResult] = field(default_factory=list)
    candidates: list[CandidateStrategy] = field(default_factory=list)
    filtered_candidates: list[CandidateStrategy] = field(default_factory=list)
    backtest_results: list[BacktestResult] = field(default_factory=list)
    evaluation_results: list[EvaluationResult] = field(default_factory=list)
    selection_result: Any | None = None
    saved_records: int = 0
    evolution_result: Any | None = None
    regime_result: RegimeDetectionResult | None = None
    compatibility: list[RegimeCompatibility] = field(default_factory=list)
    active_pool: ActivePoolResult | None = None
    continuous_evaluation: ContinuousEvaluationResult | None = None
    stage_summaries: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(slots=True)
class StrategyOptimizerOrchestrator:
    """Config-driven orchestrator for all pipeline stages."""

    container: AppContainer
    pipeline: Any
    runtime_config: RuntimeConfig
    template_registry: StrategyTemplateRegistry = field(default_factory=StrategyTemplateRegistry)
    logger_name: str = "orchestrator"

    @classmethod
    def from_config_files(
        cls,
        *,
        base_config_path: str | Path,
        override_config_path: str | Path | None = None,
    ) -> "StrategyOptimizerOrchestrator":
        """Build orchestrator from config files."""

        container = AppContainer.from_config_files(
            base_config_path=base_config_path,
            override_config_path=override_config_path,
        )
        configure_logging(container.runtime_config.logging)
        pipeline = container.build_pipeline()
        return cls(
            container=container,
            pipeline=pipeline,
            runtime_config=container.runtime_config,
        )

    @property
    def logger(self):  # noqa: ANN201
        """Return namespaced logger."""

        return get_logger(self.logger_name)

    def create_state(self, asof_timestamp: datetime | str | None = None) -> PipelineRunState:
        """Create fresh orchestration state."""

        asof = (
            datetime.now(timezone.utc)
            if asof_timestamp is None
            else parse_datetime(asof_timestamp, default_tz="UTC")
        )
        return PipelineRunState(asof_timestamp=asof)

    def run_full_pipeline(self, state: PipelineRunState) -> PipelineRunState:
        """Run all stages in fixed order."""

        stages = [
            ("01", "data_load", self.run_data_loading),
            ("02", "data_clean_validate", self.run_data_clean_validate),
            ("03", "segment", self.run_segmentation),
            ("04", "feature_build", self.run_feature_build),
            ("05", "strategy_generation", self.run_strategy_generation),
            ("06", "filtering", self.run_filtering),
            ("07", "backtest", self.run_backtest_batch),
            ("08", "evaluation", self.run_evaluation),
            ("09", "quality_filters", self.run_quality_filters),
            ("10", "selection", self.run_selection),
            ("11", "save_results", self.run_save_results),
            ("12", "evolution", self.run_evolution),
            ("13", "new_population", self.run_new_population),
            ("14", "regime_detection", self.run_regime_update),
            ("15", "active_pool_update", self.run_active_pool_update),
            ("16", "continuous_evaluation", self.run_continuous_evaluation),
        ]
        for stage_no, stage_name, func in stages:
            try:
                func(state)
            except Exception as exc:
                self.logger.exception("Stage [%s] %s failed: %s", stage_no, stage_name, exc)
                raise RuntimeError(f"Pipeline stage failed [{stage_no}:{stage_name}]") from exc
        return state

    def run_data_loading(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 1: data loading."""

        cfg = self.runtime_config.data
        raw = self.pipeline.data_service.load_raw(
            symbol=cfg.symbol,
            timeframe=cfg.timeframe,
            start=None,
            end=state.asof_timestamp,
        )
        state.stage_summaries["01_data_load"] = {
            "rows": len(raw),
            "columns": len(raw.columns),
            "symbol": cfg.symbol,
            "timeframe": cfg.timeframe,
        }
        self._log_stage("01", "data_load", state.stage_summaries["01_data_load"])
        return state

    def run_data_clean_validate(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 2: data cleaning and validation."""

        cfg = self.runtime_config.data
        prepared = self.pipeline.data_service.load_clean_validate(
            symbol=cfg.symbol,
            timeframe=cfg.timeframe,
            start=None,
            end=state.asof_timestamp,
        )
        state.prepared_data = prepared
        validation = prepared.validation_report
        cleaning = prepared.cleaning_report
        summary = {
            "rows_before": cleaning.rows_before,
            "rows_after": cleaning.rows_after,
            "duplicates_removed": cleaning.duplicates_removed + cleaning.duplicate_timestamps_removed,
            "validation_ok": int(validation.is_valid),
            "missing_bars": validation.missing_bar_count,
            "issues": len(validation.issues),
        }
        state.stage_summaries["02_data_clean_validate"] = summary
        self._log_stage("02", "data_clean_validate", summary)
        return state

    def run_segmentation(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 3: walk-forward segmentation."""

        if state.prepared_data is None:
            self.run_data_clean_validate(state)

        cfg = self.runtime_config.walkforward
        assert state.prepared_data is not None
        slices = self.pipeline.data_service.build_walkforward_slices(
            frame=state.prepared_data.cleaned_frame,
            train_bars=cfg.train_bars,
            test_bars=cfg.test_bars,
            step_bars=cfg.step_bars,
            folds=cfg.folds,
        )
        state.data_slices = slices
        summary = {
            "folds_requested": cfg.folds,
            "folds_created": len(slices),
            "first_fold": slices[0].fold_id if slices else "",
            "last_fold": slices[-1].fold_id if slices else "",
        }
        state.stage_summaries["03_segment"] = summary
        self._log_stage("03", "segment", summary)
        return state

    def run_feature_build(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 4: unified feature table build."""

        if state.prepared_data is None:
            self.run_data_clean_validate(state)

        assert state.prepared_data is not None
        indicator_names = self._resolve_indicator_names()
        event_names = self._resolve_event_names()
        feature_table = self.pipeline.feature_service.build_feature_table(
            frame=state.prepared_data.cleaned_frame,
            indicator_names=indicator_names,
            event_names=event_names,
            asof_timestamp=state.asof_timestamp,
        )
        state.feature_table = feature_table
        summary = {
            "rows": len(feature_table.frame),
            "columns": len(feature_table.frame.columns),
            "indicators": len(indicator_names),
            "events": len(event_names),
        }
        state.stage_summaries["04_feature_build"] = summary
        self._log_stage("04", "feature_build", summary)
        return state

    def run_strategy_generation(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 5: template + parameter-space candidate generation."""

        templates = self._resolve_templates()
        max_total = max(1, int(self.runtime_config.strategy_generation.max_candidates))
        random_state = int(self.runtime_config.strategy_generation.random_state)

        results: list[StrategyGenerationResult] = []
        candidates: list[CandidateStrategy] = []
        remaining = max_total
        for idx, template in enumerate(templates):
            slots_left = len(templates) - idx
            per_template = max(1, remaining // slots_left)
            result = self.pipeline.strategy_generator.generate_with_stats(
                template=template,
                parameter_space=template.params,
                generation=0,
                max_candidates=per_template,
                random_state=random_state + idx,
            )
            results.append(result)
            candidates.extend(result.candidate_strategies)
            remaining = max(0, max_total - len(candidates))

        candidates.sort(key=lambda item: item.strategy_id)
        candidates = candidates[:max_total]
        state.generation_results = results
        state.candidates = candidates
        summary = {
            "templates": len(templates),
            "generated_candidates": len(candidates),
            "max_candidates": max_total,
        }
        state.stage_summaries["05_strategy_generation"] = summary
        self._log_stage("05", "strategy_generation", summary)
        return state

    def run_filtering(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 6: cross-template deduplication and sanity filtering."""

        if not state.candidates:
            self.run_strategy_generation(state)

        filtered: list[CandidateStrategy] = []
        seen_fp: set[str] = set()
        duplicates_removed = 0
        for candidate in sorted(state.candidates, key=lambda item: item.strategy_id):
            fp = candidate.fingerprint()
            if fp in seen_fp:
                duplicates_removed += 1
                continue
            seen_fp.add(fp)
            filtered.append(candidate)

        state.filtered_candidates = filtered
        summary = {
            "input_candidates": len(state.candidates),
            "filtered_candidates": len(filtered),
            "duplicates_removed": duplicates_removed,
        }
        state.stage_summaries["06_filtering"] = summary
        self._log_stage("06", "filtering", summary)
        return state

    def run_backtest_batch(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 7: batch backtest across folds and candidates."""

        if state.feature_table is None:
            self.run_feature_build(state)
        if not state.data_slices:
            self.run_segmentation(state)
        if not state.filtered_candidates:
            self.run_filtering(state)

        assert state.feature_table is not None
        results: list[BacktestResult] = []
        failed = 0
        for data_slice in state.data_slices:
            fold_asof = data_slice.end_ts if data_slice.metadata is None else data_slice.metadata.test_end_ts
            if fold_asof > state.asof_timestamp:
                fold_asof = state.asof_timestamp
            for candidate in state.filtered_candidates:
                try:
                    result = self.pipeline.backtest_engine.run(
                        strategy=candidate,
                        feature_table=state.feature_table,
                        data_slice=data_slice,
                        asof_timestamp=fold_asof,
                    )
                    results.append(result)
                except Exception as exc:
                    failed += 1
                    self.logger.warning(
                        "Backtest failed | fold=%s strategy=%s error=%s",
                        data_slice.fold_id,
                        candidate.strategy_id,
                        exc,
                    )
        state.backtest_results = results
        summary = {
            "folds": len(state.data_slices),
            "strategies": len(state.filtered_candidates),
            "runs": len(results),
            "failed_runs": failed,
        }
        state.stage_summaries["07_backtest"] = summary
        self._log_stage("07", "backtest", summary)
        return state

    def run_evaluation(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 8: evaluate backtest results and compute scores."""

        if not state.backtest_results:
            self.run_backtest_batch(state)

        evaluations: list[EvaluationResult] = []
        for result in state.backtest_results:
            evaluation = self.pipeline.evaluation_service.evaluate_result(
                result=result,
                asof_timestamp=result.asof_timestamp,
                fold_id=result.fold_id,
            )
            evaluations.append(evaluation)
        state.evaluation_results = evaluations
        avg_score = mean([item.score_card.final_score for item in evaluations]) if evaluations else 0.0
        summary = {
            "evaluated": len(evaluations),
            "avg_final_score": round(float(avg_score), 6),
        }
        state.stage_summaries["08_evaluation"] = summary
        self._log_stage("08", "evaluation", summary)
        return state

    def run_quality_filters(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 9: quality filter pass/fail summary."""

        if not state.evaluation_results:
            self.run_evaluation(state)

        passed = [item for item in state.evaluation_results if item.quality_filter.passed]
        summary = {
            "total": len(state.evaluation_results),
            "passed": len(passed),
            "failed": len(state.evaluation_results) - len(passed),
            "pass_ratio": round(len(passed) / len(state.evaluation_results), 6) if state.evaluation_results else 0.0,
        }
        state.stage_summaries["09_quality_filters"] = summary
        self._log_stage("09", "quality_filters", summary)
        return state

    def run_selection(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 10: select survivor/elite pools."""

        if not state.evaluation_results:
            self.run_evaluation(state)
        candidates_by_id = {item.strategy_id: item for item in state.filtered_candidates}
        top_n = max(1, min(len(candidates_by_id), self.runtime_config.strategy_generation.max_candidates))
        selection = self.pipeline.evolution_service.select_from_evaluations(
            evaluations=state.evaluation_results,
            generation=0,
            top_n=top_n,
            elite_n=min(10, top_n),
            candidates_by_id=candidates_by_id,
            diversity_enabled=True,
            max_per_family=3,
            similarity_dedup_enabled=True,
        )
        state.selection_result = selection
        summary = {
            "survivors": len(selection.survivor_ids),
            "elites": len(selection.elite_ids),
            "generation": selection.generation,
        }
        state.stage_summaries["10_selection"] = summary
        self._log_stage("10", "selection", summary)
        return state

    def run_save_results(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 11: persist evaluation results."""

        if not state.evaluation_results:
            self.run_evaluation(state)

        saved = 0
        for evaluation in state.evaluation_results:
            record = StrategyResultRecord(
                strategy_id=evaluation.strategy_id,
                generation=0,
                fold_id=evaluation.fold_id,
                asof_timestamp=evaluation.asof_timestamp,
                metrics={
                    key: float(value)
                    for key, value in evaluation.metrics.as_dict().items()
                    if isinstance(value, (int, float))
                },
                final_score=float(evaluation.score_card.final_score),
                payload={
                    "passed_quality_filters": evaluation.quality_filter.passed,
                    "quality_reasons": list(evaluation.quality_filter.reasons),
                    "diagnostics": dict(evaluation.diagnostics),
                },
            )
            self.pipeline.result_store.save_record(record)
            saved += 1

        state.saved_records = saved
        summary = {"saved_records": saved}
        state.stage_summaries["11_save_results"] = summary
        self._log_stage("11", "save_results", summary)
        return state

    def run_evolution(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 12: evolve from selected pools."""

        if state.selection_result is None:
            self.run_selection(state)

        assert state.selection_result is not None
        by_id = {item.strategy_id: item for item in state.filtered_candidates}
        elite_candidates = [by_id[item] for item in state.selection_result.elite_ids if item in by_id]
        survivor_candidates = [by_id[item] for item in state.selection_result.survivor_ids if item in by_id]

        evolution_result = self.pipeline.evolution_service.evolve_with_summary(
            elite_candidates=elite_candidates,
            survivor_candidates=survivor_candidates,
            population_size=max(1, self.runtime_config.strategy_generation.max_candidates),
            generation=1,
            random_state=self.runtime_config.strategy_generation.random_state,
        )
        state.evolution_result = evolution_result
        summary = {
            "elite_input": len(elite_candidates),
            "survivor_input": len(survivor_candidates),
            "children_out": len(evolution_result.population),
        }
        state.stage_summaries["12_evolution"] = summary
        self._log_stage("12", "evolution", summary)
        return state

    def run_new_population(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 13: summarize new population."""

        if state.evolution_result is None:
            self.run_evolution(state)
        assert state.evolution_result is not None
        summary = {
            "population_size": len(state.evolution_result.population),
            "generation": state.evolution_result.generation,
        }
        state.stage_summaries["13_new_population"] = summary
        self._log_stage("13", "new_population", summary)
        return state

    def run_regime_update(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 14: detect market regime and compute compatibility."""

        if state.feature_table is None:
            self.run_feature_build(state)
        if not state.evaluation_results:
            self.run_evaluation(state)

        assert state.feature_table is not None
        regime_result = self.pipeline.regime_service.detect_historical(
            frame=state.feature_table.frame,
            asof_timestamp=state.asof_timestamp,
        )
        scores = self._strategy_score_map(state.evaluation_results)
        compatibility = self.pipeline.regime_service.analyze_compatibility(
            strategy_scores=scores,
            labels=regime_result.bar_labels,
            asof_timestamp=state.asof_timestamp,
        )
        state.regime_result = regime_result
        state.compatibility = compatibility
        current = regime_result.current_summary
        summary = {
            "bar_labels": len(regime_result.bar_labels),
            "segment_labels": len(regime_result.segment_labels),
            "current_regime": "" if current is None else current.dominant_regime,
            "compatibility_count": len(compatibility),
        }
        state.stage_summaries["14_regime_detection"] = summary
        self._log_stage("14", "regime_detection", summary)
        return state

    def run_active_pool_update(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 15: build active strategy pool."""

        if state.selection_result is None:
            self.run_selection(state)
        if state.regime_result is None:
            self.run_regime_update(state)
        if not state.evaluation_results:
            self.run_evaluation(state)

        assert state.selection_result is not None
        assert state.regime_result is not None
        active_pool = self.pipeline.adaptation_service.build_active_pool_detailed(
            selection_result=state.selection_result,
            evaluation_history=self._build_strategy_results(state.evaluation_results),
            current_regime=state.regime_result.current_summary,
            asof_timestamp=state.asof_timestamp,
            compatibility=state.compatibility,
        )
        state.active_pool = active_pool
        summary = {
            "active": len(active_pool.active),
            "standby": len(active_pool.standby),
            "inactive": len(active_pool.inactive),
        }
        state.stage_summaries["15_active_pool_update"] = summary
        self._log_stage("15", "active_pool_update", summary)
        return state

    def run_continuous_evaluation(self, state: PipelineRunState) -> PipelineRunState:
        """Stage 16: run continuous evaluation cycle."""

        if state.active_pool is None:
            self.run_active_pool_update(state)
        if not state.evaluation_results:
            self.run_evaluation(state)

        assert state.active_pool is not None
        history_records = self.pipeline.result_store.load_records(strategy_id=None)
        history_payload = [
            {
                "strategy_id": item.strategy_id,
                "score": item.final_score,
                "asof_timestamp": item.asof_timestamp,
                "metrics": item.metrics,
            }
            for item in history_records
        ]
        last_eval_ts = max((item.asof_timestamp for item in history_records), default=None)
        new_results = self._build_strategy_results(state.evaluation_results)

        current_regime = None if state.regime_result is None else state.regime_result.current_summary
        result = self.pipeline.adaptation_service.run_continuous_evaluation(
            pool=state.active_pool,
            new_results=new_results,
            historical_results=history_payload,
            asof_timestamp=state.asof_timestamp,
            current_regime=current_regime,
            last_evaluation_timestamp=last_eval_ts,
            previous_regime=None,
            cadence="daily",
            force=False,
        )
        state.continuous_evaluation = result
        summary = {
            "trigger_type": result.trigger.trigger_type,
            "should_evaluate": int(result.trigger.should_evaluate),
            "evolution_candidates": len(result.evolution_candidates),
            "decisions": len(result.decisions),
        }
        state.stage_summaries["16_continuous_evaluation"] = summary
        self._log_stage("16", "continuous_evaluation", summary)
        return state

    def _resolve_indicator_names(self) -> list[str]:
        """Resolve indicator request list from config with safe defaults."""

        if self.runtime_config.features.indicators:
            return list(self.runtime_config.features.indicators)
        return ["ema", "rsi", "atr", "bollinger"]

    def _resolve_event_names(self) -> list[str]:
        """Resolve price-action event request list from config with safe defaults."""

        if self.runtime_config.features.events:
            return list(self.runtime_config.features.events)
        return ["swings", "structure", "bias"]

    def _resolve_templates(self):  # noqa: ANN001, ANN201
        """Resolve strategy templates from configured family/template names."""

        requested = [item.lower() for item in self.runtime_config.strategy_generation.families]
        if not requested:
            requested = ["trend_continuation"]

        templates = []
        seen_names: set[str] = set()
        for name in self.template_registry.list_templates():
            template = self.template_registry.get(name)
            matches = any(
                (
                    req == template.template_name.lower(),
                    req == template.family.lower(),
                    template.template_name.lower().startswith(req),
                    template.family.lower().startswith(req),
                )
                for req in requested
            )
            if not matches:
                continue
            if template.template_name in seen_names:
                continue
            seen_names.add(template.template_name)
            templates.append(template)
        if templates:
            return templates

        fallback = [self.template_registry.get(name) for name in self.template_registry.list_templates()]
        return fallback[:1]

    def _strategy_score_map(self, evaluations: list[EvaluationResult]) -> dict[str, float]:
        """Aggregate evaluation final scores per strategy."""

        bucket: dict[str, list[float]] = {}
        for item in evaluations:
            bucket.setdefault(item.strategy_id, []).append(float(item.score_card.final_score))
        return {key: float(mean(values)) for key, values in bucket.items()}

    def _build_strategy_results(self, evaluations: list[EvaluationResult]):
        """Convert evaluations into StrategyResult list for downstream modules."""

        out = []
        for evaluation in evaluations:
            out.append(
                evaluation.to_strategy_result(
                    generation=0,
                    regime_performance=dict(evaluation.diagnostics.get("regime_performance", {}))
                    if isinstance(evaluation.diagnostics.get("regime_performance"), dict)
                    else {},
                )
            )
        return out

    def _log_stage(self, stage_no: str, stage_name: str, summary: dict[str, Any]) -> None:
        """Emit one compact stage summary log entry."""

        summary_text = ", ".join(f"{key}={value}" for key, value in sorted(summary.items()))
        self.logger.info("[%s] %s | %s", stage_no, stage_name, summary_text)


def build_orchestrator(
    *,
    config_path: str | Path,
    override_path: str | Path | None = None,
) -> StrategyOptimizerOrchestrator:
    """Factory for scripts and external callers."""

    return StrategyOptimizerOrchestrator.from_config_files(
        base_config_path=config_path,
        override_config_path=override_path,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for full orchestration run."""

    parser = argparse.ArgumentParser(description="Run full strategy optimizer pipeline.")
    parser.add_argument("--config", default="configs/base.yaml", help="Base YAML config path.")
    parser.add_argument("--override", default=None, help="Optional override YAML config path.")
    parser.add_argument("--asof", default=None, help="Optional asof timestamp (ISO-8601).")
    return parser


def main() -> int:
    """CLI entrypoint for end-to-end orchestration."""

    parser = build_parser()
    args = parser.parse_args()

    orchestrator = build_orchestrator(
        config_path=args.config,
        override_path=args.override,
    )
    state = orchestrator.create_state(asof_timestamp=args.asof)
    try:
        orchestrator.run_full_pipeline(state)
    except Exception:
        orchestrator.logger.exception("Full pipeline run failed.")
        return 1
    orchestrator.logger.info("Full pipeline run completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
