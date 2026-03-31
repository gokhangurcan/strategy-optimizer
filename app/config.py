"""Global configuration models and YAML loading helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.constants import (
    DEFAULT_BACKTEST_PARAMS,
    DEFAULT_CACHE_PATHS,
    DEFAULT_DATA_PATHS,
    DEFAULT_EXPERIMENT_PATHS,
    DEFAULT_SCORING_WEIGHTS,
    DEFAULT_TIMEZONE,
)
from app.exceptions import ConfigLoadError


@dataclass(slots=True)
class DataConfig:
    """Data paths and source defaults."""

    source_path: str | None = "data/ohlcv.csv"
    source_type: str = "csv"
    root_dir: str = DEFAULT_DATA_PATHS["root_dir"]
    raw_dir: str = DEFAULT_DATA_PATHS["raw_dir"]
    cleaned_dir: str = DEFAULT_DATA_PATHS["cleaned_dir"]
    interim_dir: str = DEFAULT_DATA_PATHS["interim_dir"]
    feature_store_dir: str = DEFAULT_DATA_PATHS["feature_store_dir"]
    symbol: str = "BTCUSDT"
    timeframe: str = "1h"
    timezone: str = DEFAULT_TIMEZONE
    train_ratio: float = 0.7


@dataclass(slots=True)
class FeatureConfig:
    """Feature-generation configuration."""

    indicators: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    timestamp_column: str = "timestamp"


@dataclass(slots=True)
class StrategyGenerationConfig:
    """Strategy generation configuration."""

    families: list[str] = field(default_factory=lambda: ["trend_continuation"])
    max_candidates: int = 100
    random_state: int = 42
    exploration_ratio: float = 0.30
    mutation_ratio: float = 0.35
    crossover_ratio: float = 0.20
    novelty_ratio: float = 0.15
    major_mutation_probability: float = 0.35
    structural_crossover_probability: float = 0.35
    novelty_template_hop_share: float = 0.18
    novelty_family_hop_share: float = 0.08
    novelty_edge_resample_share: float = 0.08
    novelty_random_injection_share: float = 0.06


@dataclass(slots=True)
class BacktestConfig:
    """Default backtest simulation parameters."""

    fees: float = float(DEFAULT_BACKTEST_PARAMS["fees"])
    slippage_bps: float = float(DEFAULT_BACKTEST_PARAMS["slippage_bps"])
    leverage: float = float(DEFAULT_BACKTEST_PARAMS["leverage"])
    position_sizing: str = str(DEFAULT_BACKTEST_PARAMS["position_sizing"])
    initial_capital: float = float(DEFAULT_BACKTEST_PARAMS["initial_capital"])


@dataclass(slots=True)
class ScoringConfig:
    """Scoring weights and quality-filter thresholds."""

    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SCORING_WEIGHTS))
    min_trade_count: int = 80
    min_profit_factor: float = 1.1
    max_drawdown: float = 0.25
    min_sample_quality: float = 0.25
    min_positive_segment_ratio: float = 0.45
    min_expectancy: float = 0.0
    min_regime_robustness: float = 0.35
    min_parameter_stability: float = 0.35
    min_oos_performance: float = -0.10
    enforce_oos_performance: bool = True
    failed_filter_penalty_floor: float = 0.08
    score_contrast_gamma: float = 1.15
    selection_max_per_family: int = 3
    selection_max_per_template: int = 2
    leaderboard_min_final_score: float = 0.05
    leaderboard_min_trades: int = 1
    leaderboard_min_profit_factor: float = 1.05
    leaderboard_min_sample_quality: float = 0.20
    leaderboard_min_expectancy: float = 0.0
    leaderboard_min_pass_ratio: float = 0.20
    leaderboard_min_consistency_score: float = 0.10
    leaderboard_semantic_max_per_group: int = 1
    leaderboard_semantic_distance_threshold: float = 0.02
    leaderboard_max_per_template: int = 5
    leaderboard_max_per_family: int = 15
    evolution_min_parent_pool_size: int = 4
    evolution_parent_min_trades: int = 1
    evolution_parent_min_score: float = 0.02
    evolution_parent_min_pass_ratio: float = 0.0

    @property
    def score_weights(self) -> dict[str, float]:
        """Compatibility alias used by previous modules."""

        return self.weights


@dataclass(slots=True)
class ExperimentPathsConfig:
    """Experiment artifact paths."""

    root_dir: str = DEFAULT_EXPERIMENT_PATHS["root_dir"]
    runs_dir: str = DEFAULT_EXPERIMENT_PATHS["runs_dir"]
    reports_dir: str = DEFAULT_EXPERIMENT_PATHS["reports_dir"]
    checkpoints_dir: str = DEFAULT_EXPERIMENT_PATHS["checkpoints_dir"]


@dataclass(slots=True)
class CachePathsConfig:
    """Cache paths for reusable computations."""

    root_dir: str = DEFAULT_CACHE_PATHS["root_dir"]
    feature_cache_dir: str = DEFAULT_CACHE_PATHS["feature_cache_dir"]
    backtest_cache_dir: str = DEFAULT_CACHE_PATHS["backtest_cache_dir"]
    regime_cache_dir: str = DEFAULT_CACHE_PATHS["regime_cache_dir"]


@dataclass(slots=True)
class StorageConfig:
    """Result storage settings."""

    root_dir: str = "artifacts/results"
    file_format: str = "jsonl"


@dataclass(slots=True)
class WalkForwardConfig:
    """Walk-forward cycle settings."""

    train_bars: int = 2000
    test_bars: int = 500
    step_bars: int = 250
    folds: int = 5


@dataclass(slots=True)
class LoggingConfig:
    """Application logging settings."""

    level: str = "INFO"
    log_to_console: bool = True
    log_to_file: bool = True
    log_dir: str = "artifacts/logs"
    file_name: str = "strategy_optimizer.log"
    max_bytes: int = 5_000_000
    backup_count: int = 3


@dataclass(slots=True)
class RuntimeConfig:
    """Global runtime configuration for all system phases."""

    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    strategy_generation: StrategyGenerationConfig = field(default_factory=StrategyGenerationConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    experiments: ExperimentPathsConfig = field(default_factory=ExperimentPathsConfig)
    cache: CachePathsConfig = field(default_factory=CachePathsConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    walkforward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @property
    def evaluation(self) -> ScoringConfig:
        """Compatibility alias for modules expecting `config.evaluation`."""

        return self.scoring

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RuntimeConfig":
        """Build runtime config from dictionary payload."""

        def _section(name: str) -> dict[str, Any]:
            value = payload.get(name, {})
            return value if isinstance(value, dict) else {}

        scoring_payload = _section("scoring") or _section("evaluation")

        return cls(
            data=DataConfig(**_section("data")),
            features=FeatureConfig(**_section("features")),
            strategy_generation=StrategyGenerationConfig(**_section("strategy_generation")),
            backtest=BacktestConfig(**_section("backtest")),
            scoring=ScoringConfig(**scoring_payload),
            experiments=ExperimentPathsConfig(**_section("experiments")),
            cache=CachePathsConfig(**_section("cache")),
            storage=StorageConfig(**_section("storage")),
            walkforward=WalkForwardConfig(**_section("walkforward")),
            logging=LoggingConfig(**_section("logging")),
        )

    @classmethod
    def from_yaml_files(
        cls,
        base_config_path: str | Path,
        override_config_path: str | Path | None = None,
    ) -> "RuntimeConfig":
        """Load and merge YAML configs into one typed runtime config."""

        base_payload = load_yaml_config(Path(base_config_path))
        if override_config_path is not None:
            override_payload = load_yaml_config(Path(override_config_path))
            merged = deep_merge(base_payload, override_payload)
        else:
            merged = base_payload
        return cls.from_dict(merged)

    def to_dict(self) -> dict[str, Any]:
        """Serialize runtime config to dictionary."""

        return asdict(self)


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load one YAML file into dictionary payload."""

    if not path.exists():
        return {}

    try:
        import yaml  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment.
        raise ConfigLoadError("PyYAML is required to load YAML configs.") from exc

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge dictionaries without mutating inputs."""

    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def example_config() -> dict[str, Any]:
    """Return an example config payload for documentation and quickstarts."""

    return RuntimeConfig().to_dict()
