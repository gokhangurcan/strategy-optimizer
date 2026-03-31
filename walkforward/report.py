"""OOS fold report and walk-forward summary builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean, median
from typing import Any, Mapping, Sequence

from walkforward.models import WalkForwardFoldResult
from walkforward.rolling_windows import WalkForwardWindow


@dataclass(slots=True)
class WalkForwardSummary:
    """Aggregate summary across all walk-forward folds."""

    fold_count: int
    completed_folds: int
    avg_oos_return: float
    median_oos_return: float
    cumulative_oos_return: float
    positive_oos_ratio: float
    best_fold_id: str | None
    worst_fold_id: str | None
    total_unique_winners: int
    winners: list[str] = field(default_factory=list)
    diagnostics: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class WalkForwardReport:
    """Walk-forward reporting bundle: fold results + summary."""

    fold_results: list[WalkForwardFoldResult] = field(default_factory=list)
    summary: WalkForwardSummary | None = None
    oos_by_fold: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class WalkForwardReportBuilder:
    """Build per-fold OOS diagnostics and global walk-forward summary."""

    def build_fold_result(
        self,
        *,
        window: WalkForwardWindow,
        evaluation_payload: Mapping[str, Any] | None = None,
    ) -> WalkForwardFoldResult:
        """Convert one evaluated window into `WalkForwardFoldResult`."""

        payload = evaluation_payload or {}
        winner_ids = self._extract_winner_ids(payload)
        oos_metrics = self._extract_oos_metrics(payload)

        if "oos_return" not in oos_metrics:
            oos_metrics["oos_return"] = _fallback_oos_return(window)
        diagnostics: dict[str, float] = {
            "oos_return": float(oos_metrics.get("oos_return", 0.0)),
            "oos_net_pnl": float(oos_metrics.get("oos_net_pnl", 0.0)),
            "oos_trade_count": float(oos_metrics.get("oos_trade_count", 0.0)),
            "winner_count": float(len(winner_ids)),
            "train_rows": float(window.train_rows),
            "test_rows": float(window.test_rows),
        }

        return WalkForwardFoldResult(
            fold_id=window.fold_id,
            train_start=window.train_start,
            train_end=window.train_end,
            test_start=window.test_start,
            test_end=window.test_end,
            winner_ids=winner_ids,
            diagnostics=diagnostics,
        )

    def summarize(self, fold_results: Sequence[WalkForwardFoldResult]) -> WalkForwardSummary:
        """Build global walk-forward summary from fold-level diagnostics."""

        results = list(fold_results)
        if not results:
            return WalkForwardSummary(
                fold_count=0,
                completed_folds=0,
                avg_oos_return=0.0,
                median_oos_return=0.0,
                cumulative_oos_return=0.0,
                positive_oos_ratio=0.0,
                best_fold_id=None,
                worst_fold_id=None,
                total_unique_winners=0,
            )

        oos_values = [float(item.diagnostics.get("oos_return", 0.0)) for item in results]
        fold_pairs = list(zip([item.fold_id for item in results], oos_values))
        best_fold_id = max(fold_pairs, key=lambda item: (item[1], item[0]))[0]
        worst_fold_id = min(fold_pairs, key=lambda item: (item[1], item[0]))[0]

        cumulative = 1.0
        positive = 0
        winners: set[str] = set()
        for result, oos_value in zip(results, oos_values):
            cumulative *= 1.0 + oos_value
            if oos_value > 0.0:
                positive += 1
            winners.update(result.winner_ids)

        avg_oos = float(mean(oos_values))
        med_oos = float(median(oos_values))
        cumulative_oos = float(cumulative - 1.0)
        positive_ratio = float(positive / len(results))

        return WalkForwardSummary(
            fold_count=len(results),
            completed_folds=len(results),
            avg_oos_return=avg_oos,
            median_oos_return=med_oos,
            cumulative_oos_return=cumulative_oos,
            positive_oos_ratio=positive_ratio,
            best_fold_id=best_fold_id,
            worst_fold_id=worst_fold_id,
            total_unique_winners=len(winners),
            winners=sorted(winners),
            diagnostics={
                "max_oos_return": max(oos_values),
                "min_oos_return": min(oos_values),
                "oos_std_proxy": float(mean(abs(value - avg_oos) for value in oos_values)),
            },
        )

    def build_report(
        self,
        *,
        fold_results: Sequence[WalkForwardFoldResult],
        metadata: Mapping[str, Any] | None = None,
    ) -> WalkForwardReport:
        """Build complete report bundle with fold-level and summary data."""

        results = list(fold_results)
        summary = self.summarize(results)
        return WalkForwardReport(
            fold_results=results,
            summary=summary,
            oos_by_fold={item.fold_id: float(item.diagnostics.get("oos_return", 0.0)) for item in results},
            metadata=dict(metadata or {}),
        )

    def _extract_winner_ids(self, payload: Mapping[str, Any]) -> list[str]:
        """Extract fold winner ids from flexible payload formats."""

        explicit = payload.get("winner_ids")
        if isinstance(explicit, list):
            return sorted(str(item) for item in explicit)

        selection = payload.get("selection_result")
        if selection is not None and hasattr(selection, "elite_ids"):
            elite_ids = getattr(selection, "elite_ids")
            if isinstance(elite_ids, list):
                return sorted(str(item) for item in elite_ids)
        if isinstance(selection, Mapping):
            elite = selection.get("elite_ids")
            if isinstance(elite, list):
                return sorted(str(item) for item in elite)
        return []

    def _extract_oos_metrics(self, payload: Mapping[str, Any]) -> dict[str, float]:
        """Extract OOS metric set from flexible payload structures."""

        for key in ("oos_metrics", "oos", "test_metrics", "metrics"):
            value = payload.get(key)
            if isinstance(value, Mapping):
                return _normalize_oos_metrics(value)
        summary = payload.get("summary")
        if isinstance(summary, Mapping):
            return _normalize_oos_metrics(summary)
        return {}


def _normalize_oos_metrics(raw: Mapping[str, Any]) -> dict[str, float]:
    """Normalize known OOS metric aliases into canonical keys."""

    oos_return = _first_float(raw, "oos_return", "total_return", "total_return_pct", "return_pct")
    net_pnl = _first_float(raw, "oos_net_pnl", "net_pnl", "net_profit")
    trade_count = _first_float(raw, "oos_trade_count", "trade_count", "total_trades")
    out: dict[str, float] = {}
    if oos_return is not None:
        out["oos_return"] = oos_return
    if net_pnl is not None:
        out["oos_net_pnl"] = net_pnl
    if trade_count is not None:
        out["oos_trade_count"] = trade_count
    return out


def _first_float(mapping: Mapping[str, Any], *keys: str) -> float | None:
    """Return first castable float from keys."""

    for key in keys:
        if key not in mapping:
            continue
        try:
            return float(mapping[key])
        except (TypeError, ValueError):
            continue
    return None


def _fallback_oos_return(window: WalkForwardWindow) -> float:
    """Fallback OOS return from raw test close series."""

    if "close" not in window.test_df.columns or len(window.test_df) < 2:
        return 0.0
    first = float(window.test_df["close"].iloc[0])
    last = float(window.test_df["close"].iloc[-1])
    if first == 0.0:
        return 0.0
    return (last / first) - 1.0
