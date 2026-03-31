"""Regime compatibility and active-pool assembly smoke tests."""

from __future__ import annotations

from datetime import datetime, timezone
import unittest

from adaptation.active_pool import ActivePoolAssembler
from evolution.models import ElitePool, SelectionCandidate, SelectionResult, SurvivorPool
from regime.compatibility import RegimeCompatibilityEngine
from regime.models import CurrentRegimeSummary
from strategies.models import StrategyResult


def _make_selection_result() -> SelectionResult:
    """Build deterministic selection fixture."""

    elite_candidates = [
        SelectionCandidate(
            strategy_id="trend_continuation_001",
            final_score=0.68,
            pre_filter_score=0.66,
            post_filter_score=0.68,
            passed_quality_filters=True,
            family="trend_continuation",
            template_name="trend_continuation",
        ),
        SelectionCandidate(
            strategy_id="mean_reversion_001",
            final_score=0.62,
            pre_filter_score=0.60,
            post_filter_score=0.62,
            passed_quality_filters=True,
            family="mean_reversion",
            template_name="mean_reversion",
        ),
    ]
    survivor_candidates = [
        SelectionCandidate(
            strategy_id="breakout_expansion_001",
            final_score=0.59,
            pre_filter_score=0.58,
            post_filter_score=0.59,
            passed_quality_filters=True,
            family="breakout_expansion",
            template_name="breakout_expansion",
        ),
    ]
    return SelectionResult(
        generation=3,
        elite_ids=[item.strategy_id for item in elite_candidates],
        survivor_ids=[item.strategy_id for item in survivor_candidates],
        elite_pool=ElitePool(candidates=elite_candidates),
        survivor_pool=SurvivorPool(candidates=survivor_candidates),
    )


def _make_history() -> list[StrategyResult]:
    """Build strategy historical performance fixture."""

    now = datetime(2024, 1, 3, tzinfo=timezone.utc)
    return [
        StrategyResult(
            strategy_id="trend_continuation_001",
            generation=1,
            fold_id="f1",
            metrics={},
            score=0.67,
            regime_performance={
                "bullish trend": 0.74,
                "bearish trend": 0.44,
                "range": 0.53,
                "high volatility": 0.66,
                "expansion": 0.71,
            },
            created_at=now,
        ),
        StrategyResult(
            strategy_id="mean_reversion_001",
            generation=1,
            fold_id="f1",
            metrics={},
            score=0.61,
            regime_performance={
                "bullish trend": 0.45,
                "bearish trend": 0.52,
                "range": 0.76,
                "low volatility": 0.71,
                "squeeze": 0.75,
            },
            created_at=now,
        ),
        StrategyResult(
            strategy_id="breakout_expansion_001",
            generation=1,
            fold_id="f1",
            metrics={},
            score=0.58,
            regime_performance={
                "bullish trend": 0.69,
                "bearish trend": 0.61,
                "range": 0.43,
                "high volatility": 0.73,
                "expansion": 0.78,
            },
            created_at=now,
        ),
    ]


def _make_regime_summary() -> CurrentRegimeSummary:
    """Build current regime summary fixture."""

    now = datetime(2024, 1, 4, tzinfo=timezone.utc)
    return CurrentRegimeSummary(
        asof_timestamp=now,
        lookback_bars=100,
        current_label=None,
        dominant_regime="bullish trend",
        dominant_volatility="high volatility",
        dominant_pattern="expansion",
        confidence=0.75,
        regime_distribution={"bullish trend": 0.70, "range": 0.30},
        volatility_distribution={"high volatility": 0.80, "normal volatility": 0.20},
        pattern_distribution={"expansion": 0.70, "neutral": 0.30},
        tags=("bullish trend", "high volatility", "expansion"),
    )


class RegimeCompatibilityActivePoolSmokeTest(unittest.TestCase):
    """Smoke checks for compatibility mapping and active-pool assembly."""

    def test_historical_mapping_and_compatibility(self) -> None:
        """Compatibility engine should map history and score candidates."""

        engine = RegimeCompatibilityEngine()
        history = _make_history()
        mapping = engine.build_historical_mapping(history)
        self.assertIn("trend_continuation_001", mapping)
        self.assertGreater(mapping["trend_continuation_001"].tag_scores.get("bullish trend", 0.0), 0.0)

        summary = _make_regime_summary()
        compatibility = engine.score_candidates(
            strategy_ids=["trend_continuation_001", "mean_reversion_001"],
            current_regime=summary,
            history=mapping,
            asof_timestamp=summary.asof_timestamp,
        )
        self.assertEqual(len(compatibility), 2)
        for item in compatibility:
            self.assertGreaterEqual(item.score, 0.0)
            self.assertLessEqual(item.score, 1.0)

    def test_active_pool_assembly_status_and_weights(self) -> None:
        """Assembler should create active/standby/inactive with normalized active weights."""

        assembler = ActivePoolAssembler()
        result = assembler.assemble(
            selection_result=_make_selection_result(),
            evaluation_history=_make_history(),
            current_regime=_make_regime_summary(),
            asof_timestamp=datetime(2024, 1, 4, tzinfo=timezone.utc),
            recent_scores={
                "trend_continuation_001": 0.66,
                "mean_reversion_001": 0.54,
                "breakout_expansion_001": 0.63,
            },
            degradation_penalties={
                "trend_continuation_001": 0.05,
                "mean_reversion_001": 0.10,
                "breakout_expansion_001": 0.04,
            },
        )
        self.assertGreater(len(result.active), 0)
        self.assertGreaterEqual(len(result.standby), 0)
        total_weight = sum(item.weight for item in result.active)
        self.assertAlmostEqual(total_weight, 1.0, places=6)
        for item in result.active:
            self.assertEqual(item.status, "active")

    def test_active_pool_is_deterministic(self) -> None:
        """Same input should produce same ranking order and weights."""

        assembler = ActivePoolAssembler()
        kwargs = {
            "selection_result": _make_selection_result(),
            "evaluation_history": _make_history(),
            "current_regime": _make_regime_summary(),
            "asof_timestamp": datetime(2024, 1, 4, tzinfo=timezone.utc),
            "recent_scores": {
                "trend_continuation_001": 0.66,
                "mean_reversion_001": 0.54,
                "breakout_expansion_001": 0.63,
            },
            "degradation_penalties": {
                "trend_continuation_001": 0.05,
                "mean_reversion_001": 0.10,
                "breakout_expansion_001": 0.04,
            },
        }
        first = assembler.assemble(**kwargs)
        second = assembler.assemble(**kwargs)
        self.assertEqual(
            [(item.strategy_id, item.rank, round(item.weight, 8)) for item in first.all_strategies],
            [(item.strategy_id, item.rank, round(item.weight, 8)) for item in second.all_strategies],
        )


if __name__ == "__main__":
    unittest.main()
