"""Application layer exports with lazy imports to avoid circular dependencies."""

from __future__ import annotations

from typing import Any

__all__ = [
    "AppContainer",
    "DataCatalogService",
    "OptimizationRunManager",
    "PipelineRunState",
    "ResultQueryService",
    "RunStateRegistry",
    "RuntimeConfig",
    "StrategyDetailService",
    "StrategyOptimizerPipeline",
    "StrategyOptimizerOrchestrator",
    "build_orchestrator",
    "configure_logging",
    "get_logger",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve public exports."""

    if name == "AppContainer":
        from app.container import AppContainer

        return AppContainer
    if name == "RuntimeConfig":
        from app.config import RuntimeConfig

        return RuntimeConfig
    if name == "DataCatalogService":
        from app.data_catalog import DataCatalogService

        return DataCatalogService
    if name == "OptimizationRunManager":
        from app.run_manager import OptimizationRunManager

        return OptimizationRunManager
    if name == "ResultQueryService":
        from app.result_queries import ResultQueryService

        return ResultQueryService
    if name == "StrategyDetailService":
        from app.strategy_detail_service import StrategyDetailService

        return StrategyDetailService
    if name == "RunStateRegistry":
        from app.state import RunStateRegistry

        return RunStateRegistry
    if name == "StrategyOptimizerPipeline":
        from app.pipeline import StrategyOptimizerPipeline

        return StrategyOptimizerPipeline
    if name == "PipelineRunState":
        from app.main import PipelineRunState

        return PipelineRunState
    if name == "StrategyOptimizerOrchestrator":
        from app.main import StrategyOptimizerOrchestrator

        return StrategyOptimizerOrchestrator
    if name == "build_orchestrator":
        from app.main import build_orchestrator

        return build_orchestrator
    if name == "configure_logging":
        from app.logger import configure_logging

        return configure_logging
    if name == "get_logger":
        from app.logger import get_logger

        return get_logger
    raise AttributeError(f"module 'app' has no attribute {name!r}")
