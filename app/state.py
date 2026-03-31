"""In-memory run state models for UI-facing optimizer services."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

from app.models import DatasetEntry, OptimizationRunConfig, OptimizationRunStatus
from app.pandas_compat import pd
from app.utils import utc_now
from backtest.models import BacktestResult
from data.models import DataPreparationResult, DataSlice
from evaluation.models import EvaluationResult
from features.models import FeatureTable
from strategies.models import CandidateStrategy


@dataclass(slots=True)
class StrategyRunArtifact:
    """Per-strategy runtime artifact for query and detail services."""

    run_id: str
    symbol: str
    timeframe: str
    strategy: CandidateStrategy
    generation: int
    backtests: list[BacktestResult] = field(default_factory=list)
    evaluations: list[EvaluationResult] = field(default_factory=list)
    regime_fit_score: float | None = None
    ranking_score: float | None = None
    status: str = "candidate"
    selection_tags: list[str] = field(default_factory=list)
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def strategy_id(self) -> str:
        """Return strategy identifier."""

        return self.strategy.strategy_id


@dataclass(slots=True)
class GenerationRuntimeState:
    """Generation-level execution metadata."""

    run_id: str
    generation: int
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None
    tested_strategy_count: int = 0
    best_score: float = 0.0
    strategy_ids: list[str] = field(default_factory=list)
    elite_ids: list[str] = field(default_factory=list)
    survivor_ids: list[str] = field(default_factory=list)
    current_regime: str = ""
    message: str = ""


@dataclass(slots=True)
class OptimizationRunState:
    """Mutable run state tracked by `OptimizationRunManager`."""

    status: OptimizationRunStatus
    dataset: DatasetEntry
    config: OptimizationRunConfig
    prepared_data: DataPreparationResult | None = None
    data_slices: list[DataSlice] = field(default_factory=list)
    feature_table: FeatureTable | None = None
    strategy_artifacts: dict[str, StrategyRunArtifact] = field(default_factory=dict)
    generations: dict[int, GenerationRuntimeState] = field(default_factory=dict)
    current_population: list[CandidateStrategy] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    latest_compatibility: dict[str, float] = field(default_factory=dict)
    latest_regime: str = ""
    cleaned_frame: pd.DataFrame | None = None
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    worker: threading.Thread | None = field(default=None, repr=False)

    def set_stage(self, stage: str, message: str = "") -> None:
        """Update stage/status atomically."""

        with self.lock:
            self.status.current_stage = stage
            self.status.status = "running"
            self.status.message = message
            self.status.last_updated = utc_now()
            if message:
                self._append_message_unlocked(message)

    def set_failed(self, message: str) -> None:
        """Mark run as failed."""

        with self.lock:
            self.status.status = "failed"
            self.status.error = message
            self.status.message = message
            self.status.end_time = utc_now()
            self.status.last_updated = self.status.end_time
            self._append_message_unlocked(f"FAILED: {message}")

    def set_completed(self, message: str = "completed") -> None:
        """Mark run as completed."""

        with self.lock:
            self.status.status = "completed"
            self.status.message = message
            self.status.end_time = utc_now()
            self.status.last_updated = self.status.end_time
            self._append_message_unlocked(message)

    def add_message(self, message: str) -> None:
        """Append one timestamped message."""

        with self.lock:
            self._append_message_unlocked(message)
            self.status.last_updated = utc_now()

    def snapshot_status(self) -> OptimizationRunStatus:
        """Return immutable status snapshot."""

        with self.lock:
            return replace(self.status)

    @property
    def is_terminal(self) -> bool:
        """Return true when run is no longer active."""

        return self.status.status in {"completed", "failed"}

    def _append_message_unlocked(self, message: str) -> None:
        """Append message while lock is already held."""

        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        self.messages.append(f"[{stamp}] {message}")
        self.messages = self.messages[-300:]


@dataclass(slots=True)
class RunStateRegistry:
    """Thread-safe in-memory registry for optimizer runs."""

    _runs: dict[str, OptimizationRunState] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def add(self, run: OptimizationRunState) -> None:
        """Register run state."""

        with self._lock:
            self._runs[run.status.run_id] = run

    def get(self, run_id: str) -> OptimizationRunState | None:
        """Return run by id."""

        with self._lock:
            return self._runs.get(run_id)

    def list(self) -> list[OptimizationRunState]:
        """Return all runs sorted by recency."""

        with self._lock:
            runs = list(self._runs.values())
        runs.sort(key=lambda item: item.status.start_time, reverse=True)
        return runs

    def find_strategy(
        self,
        strategy_id: str,
        *,
        run_id: str | None = None,
        symbol: str | None = None,
        timeframe: str | None = None,
    ) -> tuple[OptimizationRunState, StrategyRunArtifact] | None:
        """Find strategy artifact in all runs with optional filters."""

        if run_id:
            run = self.get(run_id)
            if run is None:
                return None
            with run.lock:
                artifact = run.strategy_artifacts.get(strategy_id)
                if artifact is None:
                    return None
                return run, artifact

        for run in self.list():
            with run.lock:
                if symbol and run.status.symbol.upper() != symbol.upper():
                    continue
                if timeframe and run.status.timeframe.lower() != timeframe.lower():
                    continue
                artifact = run.strategy_artifacts.get(strategy_id)
                if artifact is not None:
                    return run, artifact
        return None
