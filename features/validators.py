"""Validation utilities for unified feature layer."""

from __future__ import annotations

from dataclasses import dataclass

from app.exceptions import FeatureLayerError
from app.pandas_compat import pd
from features.schemas import FeatureSchema, FeatureValidationReport


class FeatureValidationError(FeatureLayerError):
    """Raised when feature schema or merge validation fails."""


@dataclass(slots=True)
class FeatureValidator:
    """Validates base/input/event frames before feature merge."""

    schema: FeatureSchema

    def validate_base_frame(self, frame: pd.DataFrame) -> None:
        """Validate required base columns and basic index integrity."""

        missing = [column for column in self.schema.required_base_columns if column not in frame.columns]
        if missing:
            raise FeatureValidationError(f"Missing required base columns: {missing}")

        if not frame.index.is_unique:
            raise FeatureValidationError("Base frame index must be unique.")

    def validate_merge(
        self,
        *,
        base_frame: pd.DataFrame,
        indicator_frame: pd.DataFrame,
        event_frame: pd.DataFrame,
        allow_column_overwrite: bool = False,
    ) -> FeatureValidationReport:
        """Validate index alignment and column conflicts for merge."""

        issues: list[str] = []
        missing_columns: list[str] = []
        duplicate_columns: list[str] = []
        conflicting_columns: list[str] = []

        if not base_frame.index.equals(indicator_frame.index):
            issues.append("indicator_index_mismatch")
        if not base_frame.index.equals(event_frame.index):
            issues.append("event_index_mismatch")

        indicator_dups = indicator_frame.columns[indicator_frame.columns.duplicated()].tolist()
        event_dups = event_frame.columns[event_frame.columns.duplicated()].tolist()
        duplicate_columns.extend(sorted(set([*indicator_dups, *event_dups])))
        if duplicate_columns:
            issues.append("duplicate_columns_detected")

        base_cols = set(base_frame.columns)
        indicator_cols = set(indicator_frame.columns)
        event_cols = set(event_frame.columns)

        overlaps = sorted((base_cols & indicator_cols) | (base_cols & event_cols) | (indicator_cols & event_cols))
        if overlaps and not allow_column_overwrite:
            conflicting_columns.extend(overlaps)
            issues.append("column_name_conflict")

        is_valid = len(issues) == 0 and len(missing_columns) == 0
        return FeatureValidationReport(
            is_valid=is_valid,
            missing_columns=missing_columns,
            duplicate_columns=duplicate_columns,
            conflicting_columns=conflicting_columns,
            issues=issues,
        )

