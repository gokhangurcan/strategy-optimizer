"""In-memory and optional persisted feature store implementation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from app.exceptions import FeatureLayerError
from app.pandas_compat import pd
from features.models import FeatureTable
from features.schemas import FeatureMetadata


class FeatureStoreError(FeatureLayerError):
    """Raised for feature store persistence/load failures."""


@dataclass(slots=True)
class FeatureStore:
    """Feature store with in-memory cache and optional disk persistence."""

    _tables: dict[str, FeatureTable] = field(default_factory=dict)

    def put(self, table: FeatureTable, key: str | None = None) -> str:
        """Store feature table in memory and return key."""

        resolved_key = key or self._resolve_key(table)
        self._tables[resolved_key] = table
        return resolved_key

    def get(self, key: str) -> FeatureTable:
        """Load feature table from in-memory store."""

        if key not in self._tables:
            raise FeatureStoreError(f"Feature table key not found: {key}")
        return self._tables[key]

    def list_keys(self) -> list[str]:
        """List available in-memory feature keys."""

        return sorted(self._tables.keys())

    def persist(
        self,
        key: str,
        path: str | Path,
        file_format: str = "parquet",
        include_metadata: bool = True,
    ) -> Path:
        """Persist one feature table as parquet/csv and optional metadata sidecar."""

        table = self.get(key)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fmt = file_format.lower().strip()

        if fmt == "parquet":
            try:
                table.frame.to_parquet(target, index=True)
            except Exception as exc:
                raise FeatureStoreError(
                    "Failed to persist parquet. Ensure pyarrow/fastparquet is installed."
                ) from exc
        elif fmt == "csv":
            table.frame.to_csv(target, index=True)
        else:
            raise FeatureStoreError(f"Unsupported feature store format: {file_format!r}")

        if include_metadata and table.metadata is not None:
            metadata_path = self._metadata_path(target)
            payload = _metadata_to_payload(table.metadata)
            metadata_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
            table.metadata.persisted_path = str(target)
        return target

    def load(
        self,
        path: str | Path,
        *,
        file_format: str | None = None,
        metadata_path: str | Path | None = None,
        key: str | None = None,
    ) -> str:
        """Load feature table from disk into in-memory store and return key."""

        target = Path(path)
        if not target.exists():
            raise FeatureStoreError(f"Feature file not found: {target}")

        fmt = (file_format or target.suffix.replace(".", "")).lower().strip()
        if fmt == "parquet":
            try:
                frame = pd.read_parquet(target)
            except Exception as exc:
                raise FeatureStoreError(
                    "Failed to load parquet. Ensure pyarrow/fastparquet is installed."
                ) from exc
        elif fmt == "csv":
            frame = pd.read_csv(target, index_col=0)
        else:
            raise FeatureStoreError(f"Unsupported feature file format: {fmt!r}")

        metadata = None
        meta_path = Path(metadata_path) if metadata_path is not None else self._metadata_path(target)
        if meta_path.exists():
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            metadata = _metadata_from_payload(payload)

        table = FeatureTable(
            frame=frame,
            base_columns=metadata.base_columns if metadata else [],
            feature_columns=metadata.indicator_columns if metadata else [],
            event_columns=metadata.event_columns if metadata else [],
            asof_timestamp=metadata.asof_timestamp if metadata else None,
            metadata=metadata,
        )
        resolved_key = self.put(table, key=key)
        return resolved_key

    def _resolve_key(self, table: FeatureTable) -> str:
        """Resolve in-memory key using metadata when available."""

        if table.metadata is not None:
            return table.metadata.feature_set_id
        generated = f"feature_table_{len(self._tables):04d}"
        return generated

    @staticmethod
    def _metadata_path(feature_path: Path) -> Path:
        """Build sidecar metadata path."""

        return feature_path.with_suffix(feature_path.suffix + ".meta.json")


def _metadata_to_payload(metadata: FeatureMetadata) -> dict[str, Any]:
    """Serialize metadata dataclass to JSON payload."""

    payload = asdict(metadata)
    payload["asof_timestamp"] = metadata.asof_timestamp.isoformat()
    payload["created_at"] = metadata.created_at.isoformat()
    return payload


def _metadata_from_payload(payload: dict[str, Any]) -> FeatureMetadata:
    """Deserialize metadata JSON payload into dataclass."""

    return FeatureMetadata(
        feature_set_id=payload["feature_set_id"],
        asof_timestamp=datetime.fromisoformat(payload["asof_timestamp"]),
        created_at=datetime.fromisoformat(payload["created_at"]),
        symbol=payload.get("symbol"),
        timeframe=payload.get("timeframe"),
        row_count=payload.get("row_count", 0),
        column_count=payload.get("column_count", 0),
        base_columns=payload.get("base_columns", []),
        indicator_columns=payload.get("indicator_columns", []),
        event_columns=payload.get("event_columns", []),
        tags=payload.get("tags", []),
        persisted_path=payload.get("persisted_path"),
        extra=payload.get("extra", {}),
    )

