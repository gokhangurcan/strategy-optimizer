"""Evaluation interface contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from backtest.models import BacktestResult
from evaluation.models import EvaluationResult, MetricSet, ScoreCard


class MetricCalculator(Protocol):
    """Calculates metric set from one backtest result."""

    def compute(self, result: BacktestResult, asof_timestamp: datetime, fold_id: str) -> MetricSet:
        """Return computed metrics."""


class StrategyScorer(Protocol):
    """Converts metrics into a composite score."""

    def score(self, metrics: MetricSet, asof_timestamp: datetime, fold_id: str) -> ScoreCard:
        """Return score card and quality-filter decision."""


class StrategyEvaluatorContract(Protocol):
    """Runs full evaluation and returns metrics + filter + score payload."""

    def evaluate_result(self, result: BacktestResult, asof_timestamp: datetime, fold_id: str) -> EvaluationResult:
        """Return full evaluation result."""
