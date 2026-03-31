"""Persistent runtime store for dashboard loop memory and leaderboard."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dashboard.models import DashboardCycleSnapshot, StrategyTableRow


@dataclass(slots=True)
class DashboardRuntimeStore:
    """Persist tested fingerprints, cycle summaries, and top leaderboard rows."""

    root_dir: Path
    dataset_key: str

    def __post_init__(self) -> None:
        """Ensure dataset-scoped runtime directory exists."""

        self.root_dir = Path(self.root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def load_tested_fingerprints(self) -> set[str]:
        """Load already-tested strategy fingerprints from JSONL registry."""

        out: set[str] = set()
        for payload in self._read_jsonl(self._tested_registry_path()):
            fingerprint = str(payload.get("fingerprint", "")).strip()
            if fingerprint:
                out.add(fingerprint)
        return out

    def append_tested_records(self, records: list[dict[str, Any]]) -> None:
        """Append tested-strategy records to persistent JSONL registry."""

        if not records:
            return
        self._append_jsonl(self._tested_registry_path(), records)

    def load_leaderboard(self, *, limit: int = 50) -> list[StrategyTableRow]:
        """Load persistent leaderboard rows sorted by Net % PnL descending."""

        path = self._leaderboard_path()
        if not path.exists():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        if not isinstance(payload, list):
            return []

        rows: list[StrategyTableRow] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            rows.append(StrategyTableRow.from_dict(item))
        rows.sort(key=self._leaderboard_sort_key, reverse=True)
        if limit > 0:
            rows = rows[:limit]
        return rows

    def save_leaderboard(self, rows: list[StrategyTableRow], *, limit: int = 50) -> None:
        """Persist leaderboard rows in compact JSON file."""

        sorted_rows = sorted(rows, key=self._leaderboard_sort_key, reverse=True)
        if limit > 0:
            sorted_rows = sorted_rows[:limit]
        payload = [self._sanitize_json_value(row.to_dict()) for row in sorted_rows]
        self._leaderboard_path().write_text(
            json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    def load_cycle_summaries(self, *, limit: int = 100) -> list[DashboardCycleSnapshot]:
        """Load persisted cycle summaries from JSONL file."""

        snapshots: list[DashboardCycleSnapshot] = []
        for payload in self._read_jsonl(self._cycle_summary_path()):
            snapshots.append(DashboardCycleSnapshot.from_dict(payload))
        snapshots.sort(key=lambda item: (item.cycle_index, item.generation))
        if limit > 0:
            snapshots = snapshots[-limit:]
        return snapshots

    def append_cycle_summary(self, snapshot: DashboardCycleSnapshot) -> None:
        """Append one cycle summary row to persistent JSONL stream."""

        self._append_jsonl(self._cycle_summary_path(), [snapshot.to_dict()])

    def _dataset_dir(self) -> Path:
        """Return dataset-scoped runtime directory."""

        safe = "".join(char.lower() if char.isalnum() else "_" for char in self.dataset_key).strip("_")
        safe = safe or "dataset_default"
        return self.root_dir / "dashboard_runtime" / safe

    def _tested_registry_path(self) -> Path:
        """Return tested-strategy registry file path."""

        path = self._dataset_dir() / "tested_strategies.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _leaderboard_path(self) -> Path:
        """Return persistent leaderboard file path."""

        path = self._dataset_dir() / "leaderboard_top50.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _cycle_summary_path(self) -> Path:
        """Return cycle-summary stream file path."""

        path = self._dataset_dir() / "cycle_summaries.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        """Read JSONL file best-effort and return valid object rows."""

        if not path.exists():
            return []
        out: list[dict[str, Any]] = []
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                out.append(payload)
        return out

    def _append_jsonl(self, path: Path, rows: list[dict[str, Any]]) -> None:
        """Append rows to JSONL file with deterministic key ordering."""

        if not rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for row in rows:
                safe_row = self._sanitize_json_value(row)
                handle.write(
                    json.dumps(safe_row, ensure_ascii=True, sort_keys=True, default=str, allow_nan=False) + "\n"
                )

    def _sanitize_json_value(self, value: Any) -> Any:
        """Recursively convert non-finite floats into finite values for strict JSON."""

        if isinstance(value, float):
            return value if math.isfinite(value) else 0.0
        if isinstance(value, dict):
            return {str(key): self._sanitize_json_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._sanitize_json_value(item) for item in value]
        if isinstance(value, tuple):
            return [self._sanitize_json_value(item) for item in value]
        return value

    def _leaderboard_sort_key(self, row: StrategyTableRow) -> tuple[float, float, float, float, str]:
        """Sort leaderboard by mandatory primary metric, then stable tie-breakers."""

        net_pnl_pct = float(row.net_profit if math.isfinite(float(row.net_profit)) else 0.0)
        return (
            net_pnl_pct,
            float(row.final_score),
            float(row.profit_factor),
            float(row.total_trades),
            str(row.strategy_id),
        )
