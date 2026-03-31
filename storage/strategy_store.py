"""Strategy registry store backed by SQLite."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from app.utils import utc_now
from storage.db import SQLiteDB
from storage.models import StrategyRecord
from strategies.models import StrategyConfig


@dataclass(slots=True)
class StrategyStore:
    """Persist and retrieve strategy configs + lineage metadata."""

    db: SQLiteDB

    def save_strategy_config(
        self,
        config: StrategyConfig,
        *,
        generation: int = 0,
        parent_id: str | None = None,
        lineage: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> StrategyRecord:
        """Upsert strategy config and return persisted record."""

        config.validate()
        now = utc_now()
        merged_metadata = dict(config.metadata)
        if metadata:
            merged_metadata.update(metadata)
        resolved_lineage = list(lineage or merged_metadata.get("lineage", []))
        strategy_hash = config.fingerprint()
        config_payload = asdict(config)
        config_payload["created_at"] = config.created_at.isoformat()

        self.db.execute(
            """
            INSERT INTO strategies (
                strategy_id, strategy_hash, family, template_name, generation, parent_id,
                lineage_json, config_json, metadata_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(strategy_id) DO UPDATE SET
                strategy_hash=excluded.strategy_hash,
                family=excluded.family,
                template_name=excluded.template_name,
                generation=excluded.generation,
                parent_id=COALESCE(excluded.parent_id, strategies.parent_id),
                lineage_json=excluded.lineage_json,
                config_json=excluded.config_json,
                metadata_json=excluded.metadata_json,
                updated_at=excluded.updated_at
            """,
            (
                config.id,
                strategy_hash,
                config.family,
                config.template_name,
                int(generation),
                parent_id,
                self._json_dumps(resolved_lineage),
                self._json_dumps(config_payload),
                self._json_dumps(merged_metadata),
                now.isoformat(),
                now.isoformat(),
            ),
        )

        if parent_id is not None:
            self.link_parent_child(parent_id=parent_id, child_id=config.id, relation_type="parent")
        for ancestor_id in resolved_lineage:
            if ancestor_id and ancestor_id != config.id:
                self.link_parent_child(parent_id=ancestor_id, child_id=config.id, relation_type="lineage")

        record = self.get_by_strategy_id(config.id)
        if record is None:
            raise RuntimeError(f"Failed to persist strategy config: {config.id}")
        return record

    def link_parent_child(self, *, parent_id: str, child_id: str, relation_type: str = "parent") -> None:
        """Persist parent-child relationship between strategies."""

        if not parent_id or not child_id:
            raise ValueError("Both parent_id and child_id must be provided.")
        self.db.execute(
            """
            INSERT OR IGNORE INTO strategy_lineage (
                child_strategy_id, parent_strategy_id, relation_type, created_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (child_id, parent_id, relation_type, utc_now().isoformat()),
        )

    def get_by_strategy_id(self, strategy_id: str) -> StrategyRecord | None:
        """Lookup one strategy by id."""

        row = self.db.fetch_one(
            """
            SELECT strategy_id, strategy_hash, family, template_name, generation, parent_id,
                   lineage_json, config_json, metadata_json, created_at, updated_at
            FROM strategies
            WHERE strategy_id = ?
            """,
            (strategy_id,),
        )
        return self._map_strategy_row(row) if row is not None else None

    def get_by_hash(self, strategy_hash: str) -> StrategyRecord | None:
        """Lookup one strategy by deterministic strategy hash."""

        row = self.db.fetch_one(
            """
            SELECT strategy_id, strategy_hash, family, template_name, generation, parent_id,
                   lineage_json, config_json, metadata_json, created_at, updated_at
            FROM strategies
            WHERE strategy_hash = ?
            """,
            (strategy_hash,),
        )
        return self._map_strategy_row(row) if row is not None else None

    def list_by_generation(self, generation: int) -> list[StrategyRecord]:
        """Return all strategies created in one generation."""

        rows = self.db.fetch_all(
            """
            SELECT strategy_id, strategy_hash, family, template_name, generation, parent_id,
                   lineage_json, config_json, metadata_json, created_at, updated_at
            FROM strategies
            WHERE generation = ?
            ORDER BY strategy_id ASC
            """,
            (int(generation),),
        )
        return [self._map_strategy_row(row) for row in rows]

    def list_children(self, parent_id: str) -> list[StrategyRecord]:
        """Return all direct/linked children for one parent strategy."""

        rows = self.db.fetch_all(
            """
            SELECT DISTINCT s.strategy_id, s.strategy_hash, s.family, s.template_name, s.generation, s.parent_id,
                   s.lineage_json, s.config_json, s.metadata_json, s.created_at, s.updated_at
            FROM strategy_lineage sl
            INNER JOIN strategies s ON s.strategy_id = sl.child_strategy_id
            WHERE sl.parent_strategy_id = ?
            ORDER BY s.strategy_id ASC
            """,
            (parent_id,),
        )
        return [self._map_strategy_row(row) for row in rows]

    def list_all(self) -> list[StrategyRecord]:
        """Return all strategy records in deterministic order."""

        rows = self.db.fetch_all(
            """
            SELECT strategy_id, strategy_hash, family, template_name, generation, parent_id,
                   lineage_json, config_json, metadata_json, created_at, updated_at
            FROM strategies
            ORDER BY created_at ASC, strategy_id ASC
            """
        )
        return [self._map_strategy_row(row) for row in rows]

    def _map_strategy_row(self, row: Any) -> StrategyRecord:
        """Map SQLite row into typed StrategyRecord."""

        return StrategyRecord(
            strategy_id=str(row["strategy_id"]),
            strategy_hash=str(row["strategy_hash"]),
            family=str(row["family"]),
            template_name=str(row["template_name"]),
            generation=int(row["generation"]),
            parent_id=row["parent_id"],
            lineage=self._json_loads(str(row["lineage_json"]), default=[]),
            config_payload=self._json_loads(str(row["config_json"]), default={}),
            metadata=self._json_loads(str(row["metadata_json"]), default={}),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            updated_at=datetime.fromisoformat(str(row["updated_at"])),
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
        """Serialize datetime and fallback values."""

        if isinstance(value, datetime):
            return value.isoformat()
        return str(value)
