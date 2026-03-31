"""Feature artifact persistence IO (Parquet/CSV + JSON metadata)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.pandas_compat import pd
from app.utils import fingerprint_payload
from features.models import FeatureTable
from features.schemas import FeatureMetadata
from storage.models import FeatureArtifactRecord


@dataclass(slots=True)
class FeatureStoreIO:
    """Persist and load unified feature tables for research reproducibility."""

    root_dir: Path
    default_format: str = "parquet"

    def __post_init__(self) -> None:
        """Ensure feature artifact root exists."""

        self.root_dir = Path(self.root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def save_feature_table(
        self,
        table: FeatureTable,
        *,
        feature_set_id: str | None = None,
        file_format: str | None = None,
    ) -> FeatureArtifactRecord:
        """Persist `FeatureTable` as frame file + sidecar metadata."""

        fmt = self._resolve_format(file_format)
        resolved_id = feature_set_id or self._resolve_feature_set_id(table)
        frame_path = self.root_dir / f"{resolved_id}.{fmt}"
        metadata_path = self.root_dir / f"{resolved_id}.meta.json"

        if fmt == "parquet":
            try:
                table.frame.to_parquet(frame_path, index=False)
            except Exception as exc:
                raise RuntimeError(
                    "Failed to persist parquet feature table. Install `pyarrow` or use CSV format."
                ) from exc
        elif fmt == "csv":
            table.frame.to_csv(frame_path, index=False)
        else:
            raise ValueError(f"Unsupported feature artifact format: {fmt!r}")

        artifact = self._build_artifact_record(
            table=table,
            feature_set_id=resolved_id,
            frame_path=frame_path,
            metadata_path=metadata_path,
            file_format=fmt,
        )
        metadata_path.write_text(json.dumps(self._artifact_to_payload(artifact), ensure_ascii=True, indent=2), encoding="utf-8")
        return artifact

    def load_feature_table(
        self,
        *,
        feature_set_id: str | None = None,
        frame_path: str | Path | None = None,
        file_format: str | None = None,
    ) -> FeatureTable:
        """Load feature table from persisted artifact files."""

        if feature_set_id is None and frame_path is None:
            raise ValueError("Either feature_set_id or frame_path must be provided.")

        resolved_path = Path(frame_path) if frame_path is not None else self._resolve_frame_path(feature_set_id=feature_set_id)  # type: ignore[arg-type]
        if not resolved_path.exists():
            raise FileNotFoundError(f"Feature artifact file not found: {resolved_path}")

        fmt = self._resolve_format(file_format or resolved_path.suffix.replace(".", ""))
        if fmt == "parquet":
            try:
                frame = pd.read_parquet(resolved_path)
            except Exception as exc:
                raise RuntimeError(
                    "Failed to load parquet feature table. Install `pyarrow` or use CSV artifacts."
                ) from exc
        elif fmt == "csv":
            frame = pd.read_csv(resolved_path)
        else:
            raise ValueError(f"Unsupported feature artifact format: {fmt!r}")

        metadata_payload = self._load_metadata_payload_for_frame(resolved_path)
        if metadata_payload is not None:
            artifact = self._artifact_from_payload(metadata_payload)
            feature_metadata = FeatureMetadata(
                feature_set_id=artifact.feature_set_id,
                asof_timestamp=artifact.asof_timestamp or datetime.now(timezone.utc),
                row_count=artifact.row_count,
                column_count=artifact.column_count,
                symbol=artifact.symbol,
                timeframe=artifact.timeframe,
                indicator_columns=list(artifact.feature_columns),
                event_columns=list(artifact.event_columns),
                persisted_path=str(resolved_path),
                extra=dict(artifact.extra),
            )
            feature_table = FeatureTable(
                frame=frame,
                base_columns=list(artifact.base_columns),
                feature_columns=list(artifact.feature_columns),
                event_columns=list(artifact.event_columns),
                asof_timestamp=artifact.asof_timestamp,
                metadata=feature_metadata,
            )
            return feature_table

        # Metadata sidecar is optional; infer minimal structure.
        return FeatureTable(
            frame=frame,
            base_columns=[column for column in ("timestamp", "open", "high", "low", "close", "volume") if column in frame.columns],
            feature_columns=[],
            event_columns=[],
            asof_timestamp=None,
            metadata=None,
        )

    def list_feature_artifacts(self) -> list[FeatureArtifactRecord]:
        """List all sidecar metadata records."""

        records: list[FeatureArtifactRecord] = []
        for meta_file in sorted(self.root_dir.glob("*.meta.json")):
            try:
                payload = json.loads(meta_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            records.append(self._artifact_from_payload(payload))
        return records

    def _build_artifact_record(
        self,
        *,
        table: FeatureTable,
        feature_set_id: str,
        frame_path: Path,
        metadata_path: Path,
        file_format: str,
    ) -> FeatureArtifactRecord:
        """Build typed artifact record from feature table + paths."""

        meta = table.metadata
        asof = table.asof_timestamp or (meta.asof_timestamp if meta is not None else None)
        symbol = meta.symbol if meta is not None else None
        timeframe = meta.timeframe if meta is not None else None
        extra = dict(meta.extra) if meta is not None else {}

        return FeatureArtifactRecord(
            feature_set_id=feature_set_id,
            frame_path=str(frame_path),
            metadata_path=str(metadata_path),
            file_format=file_format,
            asof_timestamp=asof,
            row_count=int(len(table.frame)),
            column_count=int(len(table.frame.columns)),
            symbol=symbol,
            timeframe=timeframe,
            base_columns=list(table.base_columns),
            feature_columns=list(table.feature_columns),
            event_columns=list(table.event_columns),
            extra=extra,
        )

    def _resolve_feature_set_id(self, table: FeatureTable) -> str:
        """Resolve deterministic feature-set id from metadata and schema."""

        if table.metadata is not None and table.metadata.feature_set_id:
            return table.metadata.feature_set_id

        fp = fingerprint_payload(
            {
                "columns": list(table.frame.columns),
                "rows": int(len(table.frame)),
                "asof_timestamp": None if table.asof_timestamp is None else table.asof_timestamp.isoformat(),
            }
        )
        return f"feature_{fp[:16]}"

    def _resolve_format(self, file_format: str | None) -> str:
        """Resolve normalized artifact file format."""

        fmt = (file_format or self.default_format).lower().strip()
        if fmt in {"pq"}:
            fmt = "parquet"
        return fmt

    def _resolve_frame_path(self, *, feature_set_id: str) -> Path:
        """Resolve frame file by trying known extensions."""

        for extension in ("parquet", "csv"):
            candidate = self.root_dir / f"{feature_set_id}.{extension}"
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No artifact found for feature_set_id={feature_set_id!r}")

    def _load_metadata_payload_for_frame(self, frame_path: Path) -> dict[str, Any] | None:
        """Load metadata sidecar if available."""

        metadata_path = frame_path.with_suffix(".meta.json")
        if not metadata_path.exists():
            metadata_path = frame_path.with_suffix(frame_path.suffix + ".meta.json")
        if not metadata_path.exists():
            return None
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        return payload

    def _artifact_to_payload(self, artifact: FeatureArtifactRecord) -> dict[str, Any]:
        """Serialize artifact record for JSON sidecar."""

        return {
            "feature_set_id": artifact.feature_set_id,
            "frame_path": artifact.frame_path,
            "metadata_path": artifact.metadata_path,
            "file_format": artifact.file_format,
            "asof_timestamp": None if artifact.asof_timestamp is None else artifact.asof_timestamp.isoformat(),
            "row_count": artifact.row_count,
            "column_count": artifact.column_count,
            "symbol": artifact.symbol,
            "timeframe": artifact.timeframe,
            "base_columns": list(artifact.base_columns),
            "feature_columns": list(artifact.feature_columns),
            "event_columns": list(artifact.event_columns),
            "extra": dict(artifact.extra),
        }

    def _artifact_from_payload(self, payload: dict[str, Any]) -> FeatureArtifactRecord:
        """Deserialize sidecar JSON payload into typed record."""

        asof_raw = payload.get("asof_timestamp")
        asof_ts = datetime.fromisoformat(asof_raw) if isinstance(asof_raw, str) and asof_raw else None
        return FeatureArtifactRecord(
            feature_set_id=str(payload.get("feature_set_id", "")),
            frame_path=str(payload.get("frame_path", "")),
            metadata_path=str(payload.get("metadata_path", "")),
            file_format=str(payload.get("file_format", self.default_format)),
            asof_timestamp=asof_ts,
            row_count=int(payload.get("row_count", 0)),
            column_count=int(payload.get("column_count", 0)),
            symbol=payload.get("symbol"),
            timeframe=payload.get("timeframe"),
            base_columns=list(payload.get("base_columns", [])),
            feature_columns=list(payload.get("feature_columns", [])),
            event_columns=list(payload.get("event_columns", [])),
            extra=dict(payload.get("extra", {})),
        )
