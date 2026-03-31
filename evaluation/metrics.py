"""Backward-compatible metrics engine wrapper."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from backtest.models import BacktestResult
from evaluation.evaluator import StrategyEvaluator
from evaluation.models import MetricSet


@dataclass(slots=True)
class MetricsEngine:
    """Compute metric set from one backtest result."""

    evaluator: StrategyEvaluator = field(default_factory=StrategyEvaluator)

    def compute(self, result: BacktestResult, asof_timestamp: datetime, fold_id: str) -> MetricSet:
        """Compute full metric set for one fold."""

        _ = asof_timestamp
        _ = fold_id
        return self.evaluator.compute_metrics(result)
