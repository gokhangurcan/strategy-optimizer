"""Dataset catalog service for symbol/timeframe-aware local files."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from app.constants import OHLCV_COLUMNS
from app.exceptions import DataLayerError
from app.models import DatasetEntry
from app.pandas_compat import pd
from app.types import PathLike
from data.data_loader import OHLCVDataLoader

_DATASET_FILENAME_PATTERN = re.compile(
    r"^(?P<symbol>[A-Za-z0-9]+)_(?P<timeframe>[A-Za-z0-9]+)\.(?P<ext>csv|parquet)$",
    flags=re.IGNORECASE,
)


@dataclass(slots=True)
class DataCatalogService:
    """Discover and resolve datasets by symbol/timeframe."""

    root_dir: PathLike = "data"
    include_row_count: bool = False
    recursive_scan: bool = True
    _entries: dict[tuple[str, str], DatasetEntry] = field(default_factory=dict, init=False, repr=False)

    def refresh(self) -> list[DatasetEntry]:
        """Scan `root_dir` and rebuild dataset index."""

        root = Path(self.root_dir).expanduser().resolve()
        if not root.exists():
            self._entries = {}
            return []

        globber = root.rglob if self.recursive_scan else root.glob
        entries: dict[tuple[str, str], DatasetEntry] = {}
        for path in sorted(globber("*")):
            if not path.is_file():
                continue
            parsed = self._parse_dataset_filename(path.name)
            if parsed is None:
                continue

            symbol, timeframe, file_type = parsed
            key = (symbol.upper(), timeframe.lower())
            row_count = self._safe_row_count(path, file_type=file_type) if self.include_row_count else None
            delimiter = self._infer_delimiter(path) if file_type == "csv" else ","
            entries[key] = DatasetEntry(
                symbol=symbol,
                timeframe=timeframe,
                file_path=str(path),
                file_type=file_type,
                row_count=row_count,
                detected_columns=OHLCV_COLUMNS,
                delimiter=delimiter,
            )
        self._entries = entries
        return self.list_all_datasets()

    def list_available_symbols(self) -> list[str]:
        """Return sorted unique symbol list."""

        self._ensure_index()
        symbols = {entry.symbol.upper() for entry in self._entries.values()}
        return sorted(symbols)

    def list_available_timeframes(self, symbol: str) -> list[str]:
        """Return sorted timeframe list for one symbol."""

        self._ensure_index()
        symbol_key = symbol.upper()
        out = {
            entry.timeframe
            for entry in self._entries.values()
            if entry.symbol.upper() == symbol_key
        }
        return sorted(out, key=_timeframe_sort_key)

    def list_all_datasets(self) -> list[DatasetEntry]:
        """Return all datasets sorted by symbol/timeframe."""

        self._ensure_index()
        return sorted(
            self._entries.values(),
            key=lambda item: (item.symbol.upper(), _timeframe_sort_key(item.timeframe), item.file_path),
        )

    def get_dataset(self, symbol: str, timeframe: str) -> DatasetEntry:
        """Resolve one dataset entry or raise `DataLayerError`."""

        self._ensure_index()
        key = (symbol.upper(), timeframe.lower())
        entry = self._entries.get(key)
        if entry is None:
            raise DataLayerError(
                f"Dataset not found for symbol={symbol!r}, timeframe={timeframe!r} under {self.root_dir!r}."
            )
        return entry

    def load_dataset_frame(
        self,
        symbol: str,
        timeframe: str,
    ) -> pd.DataFrame:
        """Load selected dataset frame with canonical OHLCV columns."""

        entry = self.get_dataset(symbol=symbol, timeframe=timeframe)
        loader = OHLCVDataLoader(
            source_path=entry.file_path,
            source_type=entry.file_type,
            timestamp_column="timestamp",
            timezone="UTC",
        )
        return loader.load(symbol=entry.symbol, timeframe=entry.timeframe, start=None, end=None)

    def _ensure_index(self) -> None:
        """Ensure index exists at first query."""

        if not self._entries:
            self.refresh()

    def _parse_dataset_filename(self, file_name: str) -> tuple[str, str, str] | None:
        """Parse `<symbol>_<timeframe>.<ext>` dataset naming convention."""

        match = _DATASET_FILENAME_PATTERN.match(file_name)
        if match is None:
            return None
        symbol = match.group("symbol").upper()
        timeframe = match.group("timeframe")
        file_type = match.group("ext").lower()
        return symbol, timeframe, file_type

    def _safe_row_count(self, path: Path, *, file_type: str) -> int | None:
        """Compute row count best-effort without raising catalog-level errors."""

        try:
            if file_type == "parquet":
                frame = pd.read_parquet(path)
                return int(len(frame))
            frame = pd.read_csv(
                path,
                header=None,
                sep=self._infer_delimiter(path),
                names=list(OHLCV_COLUMNS),
            )
            return int(len(frame))
        except Exception:
            return None

    def _infer_delimiter(self, path: Path) -> str:
        """Infer delimiter from first non-empty line."""

        try:
            with path.open("r", encoding="utf-8-sig", errors="ignore") as handle:
                for line in handle:
                    candidate = line.strip()
                    if not candidate:
                        continue
                    if "\t" in candidate:
                        return "\t"
                    if ";" in candidate:
                        return ";"
                    if "," in candidate:
                        return ","
                    break
        except OSError:
            pass
        return "\t"


def _timeframe_sort_key(value: str) -> tuple[int, int, str]:
    """Sort timeframe strings with minute/hour/day preference."""

    normalized = value.strip().lower()
    if not normalized:
        return (99, 0, value)

    unit = normalized[-1]
    number = normalized[:-1]
    try:
        amount = int(number)
    except ValueError:
        return (99, 0, value)

    if unit == "m":
        return (1, amount, value)
    if unit == "h":
        return (2, amount, value)
    if unit == "d":
        return (3, amount, value)
    if unit == "w":
        return (4, amount, value)
    return (9, amount, value)
