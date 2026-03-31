"""Unit tests for selection layer (survivor + elite pools)."""

from __future__ import annotations

from datetime import datetime, timezone
import unittest

from evaluation.models import EvaluationResult, MetricSet, QualityFilterResult, ScoreCard
from evolution.models import SelectionConfig
from evolution.selector import StrategySelector
from evolution.service import EvolutionService
from strategies.models import CandidateStrategy, ExitRule, RuleCondition, RuleSet, StrategyConfig


def _make_candidate(strategy_id: str, family: str, *, generation: int = 0) -> CandidateStrategy:
    """Build deterministic candidate for selection tests."""

    config = StrategyConfig(
        id=strategy_id,
        family=family,
        template_name=f"{family}_template",
        components=("direction", "entry", "risk"),
        params={},
        direction_rules=RuleSet(logic="all", conditions=(RuleCondition(left="close", operator="gt", right=0.0),)),
        entry_rules=RuleSet(logic="all", conditions=(RuleCondition(left="close", operator="gt", right=0.0),)),
        filter_rules=RuleSet(logic="all", conditions=tuple()),
        stop_rule=ExitRule(rule_type="fixed_pct", params={"pct": 0.01}),
        take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr": 2.0}),
    )
    return CandidateStrategy(config=config, generation=generation, lineage=[family])


def _make_eval(
    *,
    strategy_id: str,
    final_score: float,
    passed_quality: bool,
    family: str,
    strategy_hash: str | None = None,
) -> EvaluationResult:
    """Build minimal evaluation payload for selection tests."""

    score_card = ScoreCard(
        component_scores={
            "profitability": final_score,
            "risk": final_score,
            "consistency": final_score,
            "robustness": final_score,
            "sample_quality": final_score,
        },
        pre_filter_score=final_score,
        post_filter_score=final_score if passed_quality else 0.0,
        final_score=final_score if passed_quality else 0.0,
        passed_quality_filters=passed_quality,
        reasons=[] if passed_quality else ["failed_quality_filters"],
    )
    return EvaluationResult(
        strategy_id=strategy_id,
        fold_id="fold_0",
        asof_timestamp=datetime.now(timezone.utc),
        metrics=MetricSet(total_trades=100, sample_quality=0.8),
        quality_filter=QualityFilterResult(
            passed=passed_quality,
            reasons=[] if passed_quality else ["failed_quality_filters"],
        ),
        score_card=score_card,
        diagnostics={
            "family": family,
            "strategy_hash": strategy_hash,
        },
    )


class SelectionLayerTest(unittest.TestCase):
    """Validate hard-filtered and diversity-aware selection behavior."""

    def test_hard_filter_then_top_n_selection(self) -> None:
        """Only passed evaluations should survive and top-N should be applied."""

        evaluations = [
            _make_eval(strategy_id="s1", final_score=0.90, passed_quality=True, family="trend"),
            _make_eval(strategy_id="s2", final_score=0.80, passed_quality=False, family="trend"),
            _make_eval(strategy_id="s3", final_score=0.70, passed_quality=True, family="mean_rev"),
            _make_eval(strategy_id="s4", final_score=0.60, passed_quality=True, family="breakout"),
            _make_eval(strategy_id="s5", final_score=0.50, passed_quality=True, family="hybrid"),
        ]

        selector = StrategySelector(
            config=SelectionConfig(top_n=3, elite_n=2, require_quality_pass=True, diversity_enabled=False)
        )
        result = selector.select(evaluations, generation=2)

        self.assertEqual(result.survivor_ids, ["s1", "s3", "s4"])
        self.assertEqual(result.elite_ids, ["s1", "s3"])
        self.assertIsNotNone(result.report)
        self.assertEqual(result.report.removed_by_hard_filters, 1)  # type: ignore[union-attr]

    def test_family_diversity_cap(self) -> None:
        """Max-per-family should limit overrepresented families."""

        evaluations = [
            _make_eval(strategy_id="a1", final_score=0.95, passed_quality=True, family="trend"),
            _make_eval(strategy_id="a2", final_score=0.90, passed_quality=True, family="trend"),
            _make_eval(strategy_id="a3", final_score=0.85, passed_quality=True, family="trend"),
            _make_eval(strategy_id="b1", final_score=0.80, passed_quality=True, family="mean_rev"),
            _make_eval(strategy_id="c1", final_score=0.75, passed_quality=True, family="breakout"),
        ]

        selector = StrategySelector(
            config=SelectionConfig(
                top_n=4,
                elite_n=2,
                diversity_enabled=True,
                max_per_family=1,
                similarity_dedup_enabled=False,
            )
        )
        result = selector.select(evaluations, generation=3)
        families = [candidate.family for candidate in result.survivor_pool.candidates]

        self.assertEqual(len(result.survivor_ids), 3)
        self.assertEqual(families.count("trend"), 1)
        self.assertIn("mean_rev", families)
        self.assertIn("breakout", families)

    def test_similarity_dedup_infrastructure(self) -> None:
        """Same similarity hash should keep only best scoring strategy."""

        candidates = {
            "x1": _make_candidate("x1", "trend"),
            "x2": _make_candidate("x2", "trend"),
            "y1": _make_candidate("y1", "mean_rev"),
        }
        evaluations = [
            _make_eval(strategy_id="x1", final_score=0.92, passed_quality=True, family="trend", strategy_hash="cluster_x"),
            _make_eval(strategy_id="x2", final_score=0.89, passed_quality=True, family="trend", strategy_hash="cluster_x"),
            _make_eval(strategy_id="y1", final_score=0.88, passed_quality=True, family="mean_rev", strategy_hash="cluster_y"),
        ]

        service = EvolutionService()
        result = service.select_from_evaluations(
            evaluations,
            generation=4,
            top_n=5,
            elite_n=3,
            candidates_by_id=candidates,
            diversity_enabled=False,
            similarity_dedup_enabled=True,
        )

        self.assertIn("x1", result.survivor_ids)
        self.assertNotIn("x2", result.survivor_ids)
        self.assertIn("y1", result.survivor_ids)
        self.assertEqual(result.report.removed_by_similarity, 1)  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()

