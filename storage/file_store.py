"""File-based result store skeleton."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from storage.models import StrategyResultRecord


@dataclass(slots=True)
class FileResultStore:
    """Persists strategy records as JSON Lines files."""

    root_dir: Path

    def __post_init__(self) -> None:
        """Ensure storage root exists."""

        self.root_dir.mkdir(parents=True, exist_ok=True)

    def save_record(self, record: StrategyResultRecord) -> None:
        """Append one record to per-strategy JSONL file."""

        target = self.root_dir / f"{record.strategy_id}.jsonl"
        payload = asdict(record)
        payload["asof_timestamp"] = record.asof_timestamp.isoformat()
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")

    def load_records(self, strategy_id: str | None = None) -> list[StrategyResultRecord]:
        """Load records from one strategy file or all files."""

        targets = [self.root_dir / f"{strategy_id}.jsonl"] if strategy_id else sorted(self.root_dir.glob("*.jsonl"))
        records: list[StrategyResultRecord] = []
        for target in targets:
            if not target.exists():
                continue
            for line in target.read_text(encoding="utf-8").splitlines():
                payload = json.loads(line)
                records.append(
                    StrategyResultRecord(
                        strategy_id=payload["strategy_id"],
                        generation=payload["generation"],
                        fold_id=payload["fold_id"],
                        asof_timestamp=datetime.fromisoformat(payload["asof_timestamp"]),
                        metrics=payload.get("metrics", {}),
                        final_score=payload.get("final_score", 0.0),
                        payload=payload.get("payload", {}),
                    )
                )
        return records

