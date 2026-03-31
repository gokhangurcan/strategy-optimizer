"""Continuous evaluation layer smoke tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import unittest

from adaptation.continuous_evaluation import ContinuousEvaluator
from adaptation.models import ActivePoolResult, ActiveStrategy
from adaptation.triggers import ContinuousEvaluationTrigger, TriggerConfig
from regime.models import CurrentRegimeSummary, RegimeLabel
from strategies.models import StrategyResult


def _make_pool(asof: datetime) -> ActivePoolResult:
    """Build a deterministic active pool fixture."""

    return ActivePoolResult(
        asof_timestamp=asof,
        current_regime="bullish trend",
        ranking_formula="rank = 0.45*global + 0.35*regime_fit + 0.15*recent - 0.05*degradation_penalty",
        active=[
            ActiveStrategy(
                strategy_id="trend_continuation_001",
                weight=0.55,
                status="active",
                reason="initial",
                rank=1,
                ranking_score=0.73,
                component_scores={"global_score": 0.72, "regime_fit": 0.70, "recent_score": 0.68},
            ),
            ActiveStrategy(
                strategy_id="breakout_expansion_001",
                weight=0.45,
                status="active",
                reason="initial",
                rank=2,
                ranking_score=0.69,
                component_scores={"global_score": 0.71, "regime_fit": 0.67, "recent_score": 0.65},
            ),
        ],
        standby=[
            ActiveStrategy(
                strategy_id="mean_reversion_001",
                weight=0.0,
                status="standby",
                reason="initial",
                rank=3,
                ranking_score=0.58,
                component_scores={"global_score": 0.60, "regime_fit": 0.52, "recent_score": 0.57},
            )
        ],
    )


def _make_regime(asof: datetime) -> CurrentRegimeSummary:
    """Build a deterministic current regime summary."""

    return CurrentRegimeSummary(
        asof_timestamp=asof,
        lookback_bars=100,
        current_label=RegimeLabel(
            timestamp=asof,
            regime_type="bullish trend",
            confidence=0.75,
            volatility_regime="high volatility",
            volatility_pattern="expansion",
            tags=("bullish trend", "high volatility", "expansion"),
        ),
        dominant_regime="bullish trend",
        dominant_volatility="high volatility",
        dominant_pattern="expansion",
        confidence=0.75,
        regime_distribution={"bullish trend": 0.7, "range": 0.3},
        volatility_distribution={"high volatility": 0.8, "normal volatility": 0.2},
        pattern_distribution={"expansion": 0.7, "neutral": 0.3},
        tags=("bullish trend", "high volatility", "expansion"),
    )


def _series(strategy_id: str, start: datetime, values: list[float], *, generation: int) -> list[StrategyResult]:
    """Build deterministic StrategyResult series for one strategy."""

    out: list[StrategyResult] = []
    for idx, score in enumerate(values):
        out.append(
            StrategyResult(
                strategy_id=strategy_id,
                generation=generation,
                fold_id=f"f{generation}_{idx:03d}",
                metrics={},
                score=score,
                created_at=start + timedelta(hours=idx),
            )
        )
    return out


class ContinuousEvaluationSmokeTest(unittest.TestCase):
    """Contract tests for continuous evaluation pipeline."""

    def test_trigger_examples_daily_weekly_monthly(self) -> None:
        """Cadence trigger should support daily/weekly/monthly checks."""

        asof = datetime(2024, 2, 1, 12, tzinfo=timezone.utc)

        daily = ContinuousEvaluationTrigger(config=TriggerConfig(cadence="daily"))
        daily_decision = daily.decide(
            asof_timestamp=asof,
            last_evaluation_timestamp=asof - timedelta(days=1, minutes=1),
            degradation_scores={},
        )
        self.assertTrue(daily_decision.periodic_due)

        weekly = ContinuousEvaluationTrigger(config=TriggerConfig(cadence="weekly"))
        weekly_decision = weekly.decide(
            asof_timestamp=asof,
            last_evaluation_timestamp=asof - timedelta(days=7, minutes=1),
            degradation_scores={},
        )
        self.assertTrue(weekly_decision.periodic_due)

        monthly = ContinuousEvaluationTrigger(config=TriggerConfig(cadence="monthly"))
        monthly_decision = monthly.decide(
            asof_timestamp=asof,
            last_evaluation_timestamp=asof - timedelta(days=30, minutes=1),
            degradation_scores={},
        )
        self.assertTrue(monthly_decision.periodic_due)

    def test_continuous_cycle_produces_explicit_decisions(self) -> None:
        """Cycle should emit explicit decision outputs and evolution candidates."""

        asof = datetime(2024, 2, 1, 12, tzinfo=timezone.utc)
        pool = _make_pool(asof)
        evaluator = ContinuousEvaluator()

        historical = [
            *_series("trend_continuation_001", asof - timedelta(days=5), [0.70] * 20, generation=1),
            *_series("breakout_expansion_001", asof - timedelta(days=5), [0.74] * 20, generation=1),
            *_series("mean_reversion_001", asof - timedelta(days=5), [0.58] * 20, generation=1),
        ]
        new_results = [
            *_series("trend_continuation_001", asof - timedelta(hours=10), [0.69] * 10, generation=2),
            *_series("breakout_expansion_001", asof - timedelta(hours=10), [0.10] * 10, generation=2),
            *_series("mean_reversion_001", asof - timedelta(hours=10), [0.57] * 10, generation=2),
        ]

        result = evaluator.evaluate(
            pool=pool,
            new_results=new_results,
            historical_results=historical,
            asof_timestamp=asof,
            current_regime=_make_regime(asof),
            last_evaluation_timestamp=asof - timedelta(days=1, hours=1),
            cadence="daily",
        )

        self.assertTrue(result.trigger.should_evaluate)
        allowed = {"keep active", "move to standby", "deactivate", "send to evolution cycle"}
        self.assertTrue(all(item.action in allowed for item in result.decisions))
        self.assertIn("breakout_expansion_001", {item.strategy_id for item in result.decisions})
        self.assertIn("breakout_expansion_001", result.evolution_candidates)
        if result.pool.active:
            self.assertAlmostEqual(sum(item.weight for item in result.pool.active), 1.0, places=6)

    def test_not_due_returns_hold_decisions(self) -> None:
        """When trigger is not due and no events, statuses should be held."""

        asof = datetime(2024, 2, 1, 12, tzinfo=timezone.utc)
        pool = _make_pool(asof)
        evaluator = ContinuousEvaluator()

        historical = [
            *_series("trend_continuation_001", asof - timedelta(days=2), [0.70] * 12, generation=1),
            *_series("breakout_expansion_001", asof - timedelta(days=2), [0.69] * 12, generation=1),
            *_series("mean_reversion_001", asof - timedelta(days=2), [0.58] * 12, generation=1),
        ]
        new_results = [
            *_series("trend_continuation_001", asof - timedelta(hours=2), [0.70, 0.69], generation=2),
            *_series("breakout_expansion_001", asof - timedelta(hours=2), [0.69, 0.69], generation=2),
            *_series("mean_reversion_001", asof - timedelta(hours=2), [0.58, 0.58], generation=2),
        ]

        result = evaluator.evaluate(
            pool=pool,
            new_results=new_results,
            historical_results=historical,
            asof_timestamp=asof,
            current_regime=_make_regime(asof),
            last_evaluation_timestamp=asof - timedelta(hours=2),
            cadence="daily",
        )
        self.assertFalse(result.trigger.should_evaluate)
        self.assertEqual(len(result.decisions), len(pool.all_strategies))


if __name__ == "__main__":
    unittest.main()
