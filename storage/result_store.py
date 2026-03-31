"""Evaluation/result persistence store backed by SQLite."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from evaluation.models import EvaluationResult
from storage.db import SQLiteDB
from storage.models import (
    EvaluationRecord,
    GenerationRecord,
    HistoricalPerformancePoint,
    StrategyResultRecord,
)


@dataclass(slots=True)
class SQLiteResultStore:
    """Persist evaluation outputs and generation history."""

    db: SQLiteDB

    def save_record(self, record: StrategyResultRecord) -> None:
        """Backward-compatible record API used by older pipeline code."""

        self.db.execute(
            """
            INSERT INTO evaluation_results (
                strategy_id, fold_id, asof_timestamp, final_score, pre_filter_score, post_filter_score,
                passed_quality_filters, metrics_json, component_scores_json, reasons_json, diagnostics_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.strategy_id,
                record.fold_id,
                record.asof_timestamp.isoformat(),
                float(record.final_score),
                float(record.final_score),
                float(record.final_score),
                1,
                self._json_dumps(record.metrics),
                self._json_dumps({}),
                self._json_dumps([]),
                self._json_dumps(record.payload),
                datetime.utcnow().isoformat(),
            ),
        )

    def load_records(self, strategy_id: str | None = None) -> list[StrategyResultRecord]:
        """Backward-compatible load API used by older pipeline code."""

        if strategy_id is None:
            rows = self.db.fetch_all(
                """
                SELECT strategy_id, fold_id, asof_timestamp, metrics_json, final_score
                FROM evaluation_results
                ORDER BY asof_timestamp ASC
                """
            )
        else:
            rows = self.db.fetch_all(
                """
                SELECT strategy_id, fold_id, asof_timestamp, metrics_json, final_score
                FROM evaluation_results
                WHERE strategy_id = ?
                ORDER BY asof_timestamp ASC
                """,
                (strategy_id,),
            )

        records: list[StrategyResultRecord] = []
        for row in rows:
            records.append(
                StrategyResultRecord(
                    strategy_id=str(row["strategy_id"]),
                    generation=0,
                    fold_id=str(row["fold_id"]),
                    asof_timestamp=datetime.fromisoformat(str(row["asof_timestamp"])),
                    metrics=self._json_loads(str(row["metrics_json"]), default={}),
                    final_score=float(row["final_score"]),
                    payload={},
                )
            )
        return records

    def save_evaluation_result(self, result: EvaluationResult) -> EvaluationRecord:
        """Persist full evaluation payload and return stored record."""

        row_id = self.db.execute(
            """
            INSERT INTO evaluation_results (
                strategy_id, fold_id, asof_timestamp, final_score, pre_filter_score, post_filter_score,
                passed_quality_filters, metrics_json, component_scores_json, reasons_json, diagnostics_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.strategy_id,
                result.fold_id,
                result.asof_timestamp.isoformat(),
                float(result.score_card.final_score),
                float(result.score_card.pre_filter_score),
                float(result.score_card.post_filter_score),
                1 if result.quality_filter.passed else 0,
                self._json_dumps(result.metrics.as_dict() | {"diagnostics": result.metrics.diagnostics}),
                self._json_dumps(result.score_card.component_scores),
                self._json_dumps(result.quality_filter.reasons),
                self._json_dumps(result.diagnostics),
                result.created_at.isoformat(),
            ),
        )
        return EvaluationRecord(
            strategy_id=result.strategy_id,
            fold_id=result.fold_id,
            asof_timestamp=result.asof_timestamp,
            final_score=float(result.score_card.final_score),
            pre_filter_score=float(result.score_card.pre_filter_score),
            post_filter_score=float(result.score_card.post_filter_score),
            passed_quality_filters=bool(result.quality_filter.passed),
            metrics=result.metrics.as_dict(),
            component_scores=dict(result.score_card.component_scores),
            reasons=list(result.quality_filter.reasons),
            diagnostics=dict(result.diagnostics),
            created_at=result.created_at,
            row_id=row_id,
        )

    def load_evaluation_records(
        self,
        *,
        strategy_id: str | None = None,
        fold_id: str | None = None,
        limit: int | None = None,
    ) -> list[EvaluationRecord]:
        """Read evaluation records filtered by strategy/fold."""

        query = (
            "SELECT id, strategy_id, fold_id, asof_timestamp, final_score, pre_filter_score, post_filter_score, "
            "passed_quality_filters, metrics_json, component_scores_json, reasons_json, diagnostics_json, created_at "
            "FROM evaluation_results"
        )
        conditions: list[str] = []
        params: list[Any] = []
        if strategy_id is not None:
            conditions.append("strategy_id = ?")
            params.append(strategy_id)
        if fold_id is not None:
            conditions.append("fold_id = ?")
            params.append(fold_id)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY asof_timestamp DESC"
        if limit is not None and limit > 0:
            query += f" LIMIT {int(limit)}"

        rows = self.db.fetch_all(query, tuple(params))
        return [self._map_evaluation_row(row) for row in rows]

    def load_latest_evaluation(self, strategy_id: str) -> EvaluationRecord | None:
        """Return latest evaluation record for one strategy."""

        rows = self.load_evaluation_records(strategy_id=strategy_id, limit=1)
        return rows[0] if rows else None

    def save_generation_record(self, record: GenerationRecord) -> GenerationRecord:
        """Persist one generation history event."""

        row_id = self.db.execute(
            """
            INSERT INTO generation_history (
                generation, strategy_id, parent_id, status, final_score, passed_quality_filters,
                asof_timestamp, metadata_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(record.generation),
                record.strategy_id,
                record.parent_id,
                record.status,
                record.final_score,
                None if record.passed_quality_filters is None else (1 if record.passed_quality_filters else 0),
                None if record.asof_timestamp is None else record.asof_timestamp.isoformat(),
                self._json_dumps(record.metadata),
                record.created_at.isoformat(),
            ),
        )
        record.row_id = row_id
        return record

    def load_generation_history(
        self,
        *,
        strategy_id: str | None = None,
        generation: int | None = None,
    ) -> list[GenerationRecord]:
        """Load generation-history rows filtered by strategy and/or generation."""

        query = (
            "SELECT id, generation, strategy_id, parent_id, status, final_score, passed_quality_filters, "
            "asof_timestamp, metadata_json, created_at FROM generation_history"
        )
        conditions: list[str] = []
        params: list[Any] = []
        if strategy_id is not None:
            conditions.append("strategy_id = ?")
            params.append(strategy_id)
        if generation is not None:
            conditions.append("generation = ?")
            params.append(int(generation))
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY generation ASC, created_at ASC"

        rows = self.db.fetch_all(query, tuple(params))
        return [self._map_generation_row(row) for row in rows]

    def get_historical_performance(
        self,
        strategy_id: str,
        *,
        limit: int = 200,
    ) -> list[HistoricalPerformancePoint]:
        """Return time-ordered historical performance points for one strategy."""

        rows = self.db.fetch_all(
            """
            SELECT strategy_id, fold_id, asof_timestamp, final_score, metrics_json
            FROM evaluation_results
            WHERE strategy_id = ?
            ORDER BY asof_timestamp ASC
            LIMIT ?
            """,
            (strategy_id, int(limit)),
        )

        points: list[HistoricalPerformancePoint] = []
        for row in rows:
            metrics = self._json_loads(str(row["metrics_json"]), default={})
            points.append(
                HistoricalPerformancePoint(
                    strategy_id=str(row["strategy_id"]),
                    fold_id=str(row["fold_id"]),
                    asof_timestamp=datetime.fromisoformat(str(row["asof_timestamp"])),
                    final_score=float(row["final_score"]),
                    net_profit=float(metrics.get("net_profit", 0.0)),
                    total_return=float(metrics.get("total_return", 0.0)),
                    max_drawdown=float(metrics.get("max_drawdown", 0.0)),
                    total_trades=int(metrics.get("total_trades", metrics.get("trade_count", 0))),
                )
            )
        return points

    def _map_evaluation_row(self, row: Any) -> EvaluationRecord:
        """Map one SQLite row into `EvaluationRecord`."""

        return EvaluationRecord(
            strategy_id=str(row["strategy_id"]),
            fold_id=str(row["fold_id"]),
            asof_timestamp=datetime.fromisoformat(str(row["asof_timestamp"])),
            final_score=float(row["final_score"]),
            pre_filter_score=float(row["pre_filter_score"]),
            post_filter_score=float(row["post_filter_score"]),
            passed_quality_filters=bool(int(row["passed_quality_filters"])),
            metrics=self._json_loads(str(row["metrics_json"]), default={}),
            component_scores=self._json_loads(str(row["component_scores_json"]), default={}),
            reasons=self._json_loads(str(row["reasons_json"]), default=[]),
            diagnostics=self._json_loads(str(row["diagnostics_json"]), default={}),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            row_id=int(row["id"]),
        )

    def _map_generation_row(self, row: Any) -> GenerationRecord:
        """Map one SQLite row into `GenerationRecord`."""

        passed_raw = row["passed_quality_filters"]
        passed_value = None if passed_raw is None else bool(int(passed_raw))
        asof_raw = row["asof_timestamp"]
        return GenerationRecord(
            generation=int(row["generation"]),
            strategy_id=str(row["strategy_id"]),
            status=str(row["status"]),
            parent_id=row["parent_id"],
            final_score=None if row["final_score"] is None else float(row["final_score"]),
            passed_quality_filters=passed_value,
            asof_timestamp=None if asof_raw is None else datetime.fromisoformat(str(asof_raw)),
            metadata=self._json_loads(str(row["metadata_json"]), default={}),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            row_id=int(row["id"]),
        )

    def _json_dumps(self, payload: Any) -> str:
        """Serialize payload into deterministic JSON text."""

        return json.dumps(payload, ensure_ascii=True, sort_keys=True, default=self._json_default)

    def _json_loads(self, payload: str, *, default: Any) -> Any:
        """Load JSON payload with fallback."""

        if not payload:
            return default
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return default

    def _json_default(self, value: Any) -> str:
        """Serialize datetime values for JSON persistence."""

        if isinstance(value, datetime):
            return value.isoformat()
        return str(value)

