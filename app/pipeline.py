"""Main orchestration pipeline contract."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from adaptation.service import AdaptationService
from app.models import RuntimeConfig
from backtest.engine import BacktestEngine
from data.service import DataService
from evaluation.scoring import EvaluationService
from evolution.service import EvolutionService
from features.service import FeatureService
from regime.service import RegimeService
from storage.contracts import ResultStore
from strategies.generator import CandidateStrategyGenerator


@dataclass(slots=True)
class StrategyOptimizerPipeline:
    """Coordinates all layers of the strategy optimizer workflow."""

    config: RuntimeConfig
    data_service: DataService
    feature_service: FeatureService
    strategy_generator: CandidateStrategyGenerator
    backtest_engine: BacktestEngine
    evaluation_service: EvaluationService
    evolution_service: EvolutionService
    regime_service: RegimeService
    adaptation_service: AdaptationService
    result_store: ResultStore

    def run_once(self, asof_timestamp: datetime) -> dict[str, Any]:
        """Run one optimization cycle ending at `asof_timestamp`."""

        raise NotImplementedError("Pipeline execution logic is intentionally deferred in v0 skeleton.")

