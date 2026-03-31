"""Query service for leaderboard and generation-level optimizer results."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any

from app.models import OptimizationRunStatus, StrategyTableRow
from app.run_manager import OptimizationRunManager
from app.state import StrategyRunArtifact


@dataclass(slots=True)
class ResultQueryService:
    """Read optimizer results in UI-friendly sortable table format."""

    run_manager: OptimizationRunManager

    def get_best_strategies(
        self,
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
        sort_by: str = "final_score",
        ascending: bool = False,
        limit: int = 100,
        filters: dict[str, Any] | None = None,
        search: str | None = None,
        run_id: str | None = None,
        offset: int = 0,
    ) -> list[StrategyTableRow]:
        """Return best strategy rows with sorting/filtering/pagination."""

        rows = self._collect_rows(
            symbol=symbol,
            timeframe=timeframe,
            run_id=run_id,
            generation=None,
        )
        rows = self._apply_filters(rows, filters=filters, search=search)
        rows = self._sort_rows(rows, sort_by=sort_by, ascending=ascending)
        rows = self._rank_rows(rows)
        sliced = rows[max(0, offset) :]
        if limit > 0:
            sliced = sliced[:limit]
        return sliced

    def get_generation_results(
        self,
        run_id: str,
        generation: int,
        *,
        sort_by: str = "final_score",
        ascending: bool = False,
        limit: int = 100,
    ) -> list[StrategyTableRow]:
        """Return one generation's strategy rows for one run."""

        rows = self._collect_rows(
            symbol=None,
            timeframe=None,
            run_id=run_id,
            generation=generation,
        )
        rows = self._sort_rows(rows, sort_by=sort_by, ascending=ascending)
        rows = self._rank_rows(rows)
        return rows[: max(0, limit)] if limit > 0 else rows

    def get_latest_results(
        self,
        symbol: str,
        timeframe: str,
        *,
        sort_by: str = "final_score",
        ascending: bool = False,
        limit: int = 100,
    ) -> list[StrategyTableRow]:
        """Return latest run rows for selected symbol/timeframe."""

        runs = [
            run
            for run in self.run_manager.list_run_states()
            if run.status.symbol.upper() == symbol.upper()
            and run.status.timeframe.lower() == timeframe.lower()
        ]
        if not runs:
            return []
        latest = sorted(runs, key=lambda item: item.status.start_time, reverse=True)[0]
        return self.get_best_strategies(
            run_id=latest.status.run_id,
            sort_by=sort_by,
            ascending=ascending,
            limit=limit,
        )

    def get_run_status(self, run_id: str) -> OptimizationRunStatus:
        """Proxy run status from run manager."""

        return self.run_manager.get_run_status(run_id)

    def _collect_rows(
        self,
        *,
        symbol: str | None,
        timeframe: str | None,
        run_id: str | None,
        generation: int | None,
    ) -> list[StrategyTableRow]:
        """Collect rows from in-memory run artifacts."""

        latest_by_strategy: dict[str, StrategyTableRow] = {}
        for run in self.run_manager.list_run_states():
            if run_id and run.status.run_id != run_id:
                continue
            if symbol and run.status.symbol.upper() != symbol.upper():
                continue
            if timeframe and run.status.timeframe.lower() != timeframe.lower():
                continue
            with run.lock:
                for artifact in run.strategy_artifacts.values():
                    if generation is not None and artifact.generation != generation:
                        continue
                    row = self._to_row(artifact)
                    previous = latest_by_strategy.get(row.strategy_id)
                    if previous is None or row.last_updated >= previous.last_updated:
                        latest_by_strategy[row.strategy_id] = row
        return list(latest_by_strategy.values())

    def _to_row(self, artifact: StrategyRunArtifact) -> StrategyTableRow:
        """Convert one strategy artifact into table row."""

        metrics = [item.metrics for item in artifact.evaluations]
        score_cards = [item.score_card for item in artifact.evaluations]
        component_scores = self._mean_dict([card.component_scores for card in score_cards])

        net_profit = self._sum([float(item.net_profit) for item in metrics])
        total_return = self._mean([float(item.total_return) for item in metrics])
        profit_factor = self._mean([float(item.profit_factor) for item in metrics])
        expectancy = self._mean([float(item.expectancy) for item in metrics])
        win_rate = self._mean([float(item.win_rate) for item in metrics])
        avg_trade = self._mean([float(item.average_trade) for item in metrics])
        max_drawdown = max([float(item.max_drawdown) for item in metrics], default=0.0)
        recovery_factor = self._mean([float(item.recovery_factor) for item in metrics])
        total_trades = int(sum(int(item.total_trades) for item in metrics))
        final_score = self._mean([float(card.final_score) for card in score_cards])

        return StrategyTableRow(
            rank=0,
            strategy_id=artifact.strategy_id,
            family=artifact.strategy.config.family,
            template_name=artifact.strategy.config.template_name,
            symbol=artifact.symbol,
            timeframe=artifact.timeframe,
            generation=artifact.generation,
            total_trades=total_trades,
            win_rate=win_rate,
            net_profit=net_profit,
            total_return=total_return,
            profit_factor=profit_factor,
            expectancy=expectancy,
            avg_trade=avg_trade,
            max_drawdown=max_drawdown,
            recovery_factor=recovery_factor,
            consistency_score=float(component_scores.get("consistency", 0.0)),
            robustness_score=float(component_scores.get("robustness", 0.0)),
            final_score=final_score,
            regime_fit_score=artifact.regime_fit_score,
            last_updated=artifact.last_updated,
        )

    def _apply_filters(
        self,
        rows: list[StrategyTableRow],
        *,
        filters: dict[str, Any] | None,
        search: str | None,
    ) -> list[StrategyTableRow]:
        """Apply column filters and free-text search."""

        filtered = rows
        if filters:
            for key, expected in filters.items():
                filtered = [row for row in filtered if self._match_filter(row, key=key, expected=expected)]

        if search:
            text = search.strip().lower()
            if text:
                filtered = [
                    row
                    for row in filtered
                    if text in row.strategy_id.lower()
                    or text in row.family.lower()
                    or text in row.template_name.lower()
                    or text in row.symbol.lower()
                    or text in row.timeframe.lower()
                ]
        return filtered

    def _sort_rows(
        self,
        rows: list[StrategyTableRow],
        *,
        sort_by: str,
        ascending: bool,
    ) -> list[StrategyTableRow]:
        """Sort rows by selected column."""

        key_name = sort_by if sort_by in StrategyTableRow.__dataclass_fields__ else "final_score"

        def _key(row: StrategyTableRow) -> tuple[int, Any]:
            value = getattr(row, key_name, None)
            if value is None:
                return (1, 0.0)
            return (0, value)

        return sorted(rows, key=_key, reverse=not ascending)

    def _rank_rows(self, rows: list[StrategyTableRow]) -> list[StrategyTableRow]:
        """Assign deterministic rank values."""

        for idx, row in enumerate(rows, start=1):
            row.rank = idx
        return rows

    def _match_filter(self, row: StrategyTableRow, *, key: str, expected: Any) -> bool:
        """Return true when row field matches expected filter."""

        if not hasattr(row, key):
            return True
        value = getattr(row, key)

        if isinstance(expected, tuple) and len(expected) == 2:
            min_value, max_value = expected
            if min_value is not None and value < min_value:
                return False
            if max_value is not None and value > max_value:
                return False
            return True

        if isinstance(expected, dict):
            min_value = expected.get("min")
            max_value = expected.get("max")
            if min_value is not None and value < min_value:
                return False
            if max_value is not None and value > max_value:
                return False
            return True

        if isinstance(expected, (list, set, tuple)):
            return value in expected
        return value == expected

    def _mean(self, values: list[float]) -> float:
        """Deterministic arithmetic mean."""

        return float(mean(values)) if values else 0.0

    def _sum(self, values: list[float]) -> float:
        """Deterministic sum helper."""

        return float(sum(values))

    def _mean_dict(self, payloads: list[dict[str, float]]) -> dict[str, float]:
        """Average dict payloads key-by-key."""

        bucket: dict[str, list[float]] = {}
        for payload in payloads:
            for key, value in payload.items():
                bucket.setdefault(key, []).append(float(value))
        return {key: self._mean(values) for key, values in bucket.items()}
