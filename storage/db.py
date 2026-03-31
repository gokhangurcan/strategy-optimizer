"""SQLite helpers for storage persistence layer."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS strategies (
    strategy_id TEXT PRIMARY KEY,
    strategy_hash TEXT NOT NULL UNIQUE,
    family TEXT NOT NULL,
    template_name TEXT NOT NULL,
    generation INTEGER NOT NULL,
    parent_id TEXT NULL,
    lineage_json TEXT NOT NULL,
    config_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_strategies_generation ON strategies(generation);
CREATE INDEX IF NOT EXISTS idx_strategies_parent_id ON strategies(parent_id);

CREATE TABLE IF NOT EXISTS strategy_lineage (
    child_strategy_id TEXT NOT NULL,
    parent_strategy_id TEXT NOT NULL,
    relation_type TEXT NOT NULL DEFAULT 'parent',
    created_at TEXT NOT NULL,
    PRIMARY KEY (child_strategy_id, parent_strategy_id, relation_type),
    FOREIGN KEY (child_strategy_id) REFERENCES strategies(strategy_id) ON DELETE CASCADE,
    FOREIGN KEY (parent_strategy_id) REFERENCES strategies(strategy_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_strategy_lineage_parent ON strategy_lineage(parent_strategy_id);
CREATE INDEX IF NOT EXISTS idx_strategy_lineage_child ON strategy_lineage(child_strategy_id);

CREATE TABLE IF NOT EXISTS evaluation_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy_id TEXT NOT NULL,
    fold_id TEXT NOT NULL,
    asof_timestamp TEXT NOT NULL,
    final_score REAL NOT NULL,
    pre_filter_score REAL NOT NULL,
    post_filter_score REAL NOT NULL,
    passed_quality_filters INTEGER NOT NULL,
    metrics_json TEXT NOT NULL,
    component_scores_json TEXT NOT NULL,
    reasons_json TEXT NOT NULL,
    diagnostics_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (strategy_id) REFERENCES strategies(strategy_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_eval_strategy_asof ON evaluation_results(strategy_id, asof_timestamp);
CREATE INDEX IF NOT EXISTS idx_eval_fold ON evaluation_results(fold_id);

CREATE TABLE IF NOT EXISTS generation_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    generation INTEGER NOT NULL,
    strategy_id TEXT NOT NULL,
    parent_id TEXT NULL,
    status TEXT NOT NULL,
    final_score REAL NULL,
    passed_quality_filters INTEGER NULL,
    asof_timestamp TEXT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (strategy_id) REFERENCES strategies(strategy_id) ON DELETE CASCADE,
    FOREIGN KEY (parent_id) REFERENCES strategies(strategy_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_generation_strategy ON generation_history(strategy_id, generation);
CREATE INDEX IF NOT EXISTS idx_generation_id ON generation_history(generation);
"""


@dataclass(slots=True)
class SQLiteDB:
    """Thin SQLite gateway with deterministic schema bootstrap."""

    db_path: Path
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        """Ensure database exists and schema is ready."""

        self.db_path = Path(self.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield SQLite connection with row mapping enabled."""

        conn = sqlite3.connect(self.db_path, timeout=self.timeout_seconds)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create all tables/indexes when missing."""

        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            conn.commit()

    def execute(self, query: str, params: Sequence[Any] = ()) -> int:
        """Execute write query and return last inserted row id."""

        with self.connect() as conn:
            cursor = conn.execute(query, tuple(params))
            conn.commit()
            return int(cursor.lastrowid or 0)

    def execute_many(self, query: str, rows: Sequence[Sequence[Any]]) -> None:
        """Execute many-row write query in one transaction."""

        if not rows:
            return
        with self.connect() as conn:
            conn.executemany(query, rows)
            conn.commit()

    def fetch_one(self, query: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        """Execute read query and return first row when available."""

        with self.connect() as conn:
            row = conn.execute(query, tuple(params)).fetchone()
            return row

    def fetch_all(self, query: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        """Execute read query and return all rows."""

        with self.connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
            return list(rows)

