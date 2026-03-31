"""Dependency container and config loading helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.config import RuntimeConfig
from adaptation.service import AdaptationService
from backtest.engine import BacktestEngine
from backtest.models import BacktestSettings
from data.service import DataService
from evaluation.metrics import MetricsEngine
from evaluation.scoring import EvaluationService, ScoringEngine
from evolution.service import EvolutionService
from features.service import FeatureService
from indicators.registry import IndicatorRegistry
from indicators.service import IndicatorService
from price_action.registry import PriceActionRegistry
from price_action.service import PriceActionService
from regime.service import RegimeService
from storage.file_store import FileResultStore
from strategies.generator import CandidateStrategyGenerator


@dataclass(slots=True)
class AppContainer:
    """Composition root for service instances."""

    runtime_config: RuntimeConfig

    @classmethod
    def from_config_files(
        cls,
        base_config_path: str | Path,
        override_config_path: str | Path | None = None,
    ) -> "AppContainer":
        """Load config files and construct a ready-to-wire container."""

        runtime_config = RuntimeConfig.from_yaml_files(
            base_config_path=Path(base_config_path),
            override_config_path=Path(override_config_path) if override_config_path else None,
        )
        return cls(runtime_config=runtime_config)

    def build_pipeline(self) -> "StrategyOptimizerPipeline":
        """Wire default services into one pipeline instance."""

        from app.pipeline import StrategyOptimizerPipeline

        indicator_service = IndicatorService(IndicatorRegistry())
        price_action_service = PriceActionService(PriceActionRegistry())

        backtest_settings = BacktestSettings(
            fees=self.runtime_config.backtest.fees,
            slippage_bps=self.runtime_config.backtest.slippage_bps,
            leverage=self.runtime_config.backtest.leverage,
            position_sizing=self.runtime_config.backtest.position_sizing,
            initial_capital=self.runtime_config.backtest.initial_capital,
        )

        evaluation_service = EvaluationService(
            metrics_engine=MetricsEngine(),
            scoring_engine=ScoringEngine(
                score_weights=self.runtime_config.scoring.score_weights,
                min_trade_count=self.runtime_config.scoring.min_trade_count,
                min_profit_factor=self.runtime_config.scoring.min_profit_factor,
                max_drawdown=self.runtime_config.scoring.max_drawdown,
                min_sample_quality=self.runtime_config.scoring.min_sample_quality,
                min_positive_segment_ratio=self.runtime_config.scoring.min_positive_segment_ratio,
                min_expectancy=self.runtime_config.scoring.min_expectancy,
                min_regime_robustness=self.runtime_config.scoring.min_regime_robustness,
                min_parameter_stability=self.runtime_config.scoring.min_parameter_stability,
                min_oos_performance=self.runtime_config.scoring.min_oos_performance,
                enforce_oos_performance=self.runtime_config.scoring.enforce_oos_performance,
                failed_filter_penalty_floor=self.runtime_config.scoring.failed_filter_penalty_floor,
                score_contrast_gamma=self.runtime_config.scoring.score_contrast_gamma,
            ),
        )

        data_service = DataService.with_defaults(
            source_path=self.runtime_config.data.source_path or "data/ohlcv.csv",
            source_type=self.runtime_config.data.source_type,
            timestamp_column=self.runtime_config.features.timestamp_column,
            timezone=self.runtime_config.data.timezone,
        )

        return StrategyOptimizerPipeline(
            config=self.runtime_config,
            data_service=data_service,
            feature_service=FeatureService(indicator_service, price_action_service),
            strategy_generator=CandidateStrategyGenerator(),
            backtest_engine=BacktestEngine(backtest_settings),
            evaluation_service=evaluation_service,
            evolution_service=EvolutionService(),
            regime_service=RegimeService(),
            adaptation_service=AdaptationService(),
            result_store=FileResultStore(Path(self.runtime_config.storage.root_dir)),
        )
