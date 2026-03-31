"""Custom exception hierarchy for strategy optimizer foundation."""

from __future__ import annotations


class StrategyOptimizerError(Exception):
    """Base class for all domain-specific exceptions."""


class ConfigError(StrategyOptimizerError):
    """Base error for configuration loading/validation failures."""


class ConfigLoadError(ConfigError):
    """Raised when configuration source cannot be loaded."""


class ConfigValidationError(ConfigError):
    """Raised when configuration payload is invalid."""


class LoggingSetupError(StrategyOptimizerError):
    """Raised when logging setup fails."""


class PathSafetyError(StrategyOptimizerError):
    """Raised when path traversal or unsafe path operation is detected."""


class SerializationError(StrategyOptimizerError):
    """Raised when deterministic serialization/fingerprinting fails."""


class DataLayerError(StrategyOptimizerError):
    """Raised for data layer integration failures."""


class DataCatalogError(DataLayerError):
    """Raised for dataset catalog discovery/selection failures."""


class FeatureLayerError(StrategyOptimizerError):
    """Raised for feature layer integration failures."""


class BacktestError(StrategyOptimizerError):
    """Raised for backtest execution failures."""


class EvaluationError(StrategyOptimizerError):
    """Raised for metric or scoring failures."""


class EvolutionError(StrategyOptimizerError):
    """Raised for selection/evolution failures."""


class RegimeError(StrategyOptimizerError):
    """Raised for regime detection/compatibility failures."""


class AdaptationError(StrategyOptimizerError):
    """Raised for active pool and adaptation failures."""


class StorageError(StrategyOptimizerError):
    """Raised when storing/loading artifacts fails."""


class RunManagerError(StrategyOptimizerError):
    """Raised for optimizer run lifecycle failures."""


class QueryServiceError(StrategyOptimizerError):
    """Raised when query/detail service requests cannot be resolved."""
