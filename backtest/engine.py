"""Deterministic, modular backtest engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from app.constants import DEFAULT_TIMESTAMP_COLUMN, OHLCV_COLUMNS
from app.exceptions import BacktestError
from app.pandas_compat import pd
from app.utils import parse_datetime
from backtest.executor import StrategyBarSignals, evaluate_strategy_signals
from backtest.fills import build_fill
from backtest.models import BacktestResult, BacktestSettings, ExitReason, Position, PositionSide, TradeResult
from backtest.positions import PendingEntry, PositionBook
from backtest.risk import PositionSizingContext, build_sizer
from backtest.sessions import is_timestamp_in_session, parse_session_spec
from backtest.sl_tp import check_intrabar_exit, resolve_exit_targets, resolve_timeout_bars
from backtest.trade_log import TradeLedger
from data.models import DataSlice
from features.models import FeatureTable
from strategies.models import CandidateStrategy


@dataclass(slots=True)
class BacktestEngine:
    """Bar-by-bar deterministic execution engine."""

    settings: BacktestSettings = field(default_factory=BacktestSettings)

    def run(
        self,
        strategy: CandidateStrategy,
        feature_table: FeatureTable,
        data_slice: DataSlice,
        asof_timestamp: datetime,
    ) -> BacktestResult:
        """Run one strategy on one slice without lookahead."""

        try:
            config = strategy.config
            settings = self._resolve_settings(config.backtest_settings)
            settings.validate()

            frame = self._prepare_execution_frame(
                feature_table=feature_table,
                data_slice=data_slice,
                asof_timestamp=asof_timestamp,
            )
            if frame.empty:
                return BacktestResult(
                    strategy_id=config.id,
                    asof_timestamp=asof_timestamp,
                    fold_id=data_slice.fold_id,
                    settings=settings,
                    summary={
                        "final_equity": float(settings.initial_capital),
                        "total_return_pct": 0.0,
                        "trade_count": 0.0,
                    },
                    metadata={"warning": "No rows available in execution frame."},
                )

            timestamp_col = self._timestamp_column(frame)
            session_spec = parse_session_spec(settings.session, timezone=settings.session_timezone)
            sizer = build_sizer(settings)

            cash = float(settings.initial_capital)
            book = PositionBook(max_positions=settings.max_positions)
            ledger = TradeLedger(initial_capital=settings.initial_capital)

            pending_entries: list[PendingEntry] = []
            position_counter = 0
            trade_counter = 0

            for bar_index in range(len(frame)):
                row = frame.iloc[bar_index]
                timestamp = self._to_datetime(row[timestamp_col], field_name="timestamp")
                tradable = is_timestamp_in_session(timestamp, session_spec)

                pending_entries, cash, position_counter = self._execute_pending_entries(
                    frame=frame,
                    bar_index=bar_index,
                    strategy=strategy,
                    settings=settings,
                    sizer=sizer,
                    tradable=tradable,
                    cash=cash,
                    book=book,
                    ledger=ledger,
                    pending_entries=pending_entries,
                    position_counter_start=position_counter,
                )

                signals = evaluate_strategy_signals(
                    frame=frame,
                    bar_index=bar_index,
                    strategy_config=config,
                    allow_long=settings.allow_long,
                    allow_short=settings.allow_short,
                )

                closed_this_bar = False
                for position in book.positions:
                    closed, cash, trade_counter = self._maybe_close_position(
                        frame=frame,
                        bar_index=bar_index,
                        timestamp=timestamp,
                        position=position,
                        signals=signals,
                        tradable=tradable,
                        strategy_id=config.id,
                        settings=settings,
                        book=book,
                        ledger=ledger,
                        cash=cash,
                        trade_counter=trade_counter,
                    )
                    closed_this_bar = closed_this_bar or closed

                if settings.execute_on == "close":
                    immediate_entries = self._build_immediate_entries(
                        bar_index=bar_index,
                        timestamp=timestamp,
                        signals=signals,
                        settings=settings,
                        tradable=tradable,
                        book=book,
                        closed_this_bar=closed_this_bar,
                    )
                    if immediate_entries:
                        _, cash, position_counter = self._execute_pending_entries(
                            frame=frame,
                            bar_index=bar_index,
                            strategy=strategy,
                            settings=settings,
                            sizer=sizer,
                            tradable=tradable,
                            cash=cash,
                            book=book,
                            ledger=ledger,
                            pending_entries=immediate_entries,
                            position_counter_start=position_counter,
                        )
                else:
                    pending_entries = self._schedule_entries(
                        frame=frame,
                        bar_index=bar_index,
                        timestamp=timestamp,
                        signals=signals,
                        settings=settings,
                        tradable=tradable,
                        book=book,
                        pending_entries=pending_entries,
                        closed_this_bar=closed_this_bar,
                    )

                equity = self._mark_to_market_equity(frame=frame, bar_index=bar_index, cash=cash, book=book)
                ledger.snapshot_equity(timestamp=pd.Timestamp(timestamp), equity=equity)

            if len(frame) > 0 and book.has_open_positions():
                final_index = len(frame) - 1
                final_row = frame.iloc[final_index]
                final_ts = self._to_datetime(final_row[timestamp_col], field_name="timestamp")
                for position in book.positions:
                    cash, trade_counter = self._close_position(
                        frame=frame,
                        bar_index=final_index,
                        timestamp=final_ts,
                        position=position,
                        strategy_id=config.id,
                        settings=settings,
                        book=book,
                        ledger=ledger,
                        cash=cash,
                        trade_counter=trade_counter,
                        reason="end_of_data",
                        raw_exit_price=float(final_row["close"]),
                    )
                final_equity = self._mark_to_market_equity(frame=frame, bar_index=final_index, cash=cash, book=book)
                ledger.snapshot_equity(timestamp=pd.Timestamp(final_ts), equity=final_equity)

            summary_obj = ledger.build_summary()
            return BacktestResult(
                strategy_id=config.id,
                asof_timestamp=asof_timestamp,
                fold_id=data_slice.fold_id,
                settings=settings,
                trade_log=ledger.trades,
                fill_log=ledger.fills,
                equity_curve=ledger.build_equity_curve(),
                drawdown_curve=ledger.build_drawdown_curve(),
                summary=summary_obj.to_dict(),
                metadata={
                    "strategy_generation": strategy.generation,
                    "lineage": list(strategy.lineage),
                    "rows_processed": len(frame),
                    "timestamp_column": timestamp_col,
                },
            )
        except Exception as exc:  # pragma: no cover - integration guard.
            if isinstance(exc, BacktestError):
                raise
            raise BacktestError(f"Backtest run failed for strategy={strategy.config.id}: {exc}") from exc

    def _resolve_settings(self, overrides: dict[str, Any]) -> BacktestSettings:
        """Merge engine defaults with strategy-level overrides."""

        payload = asdict(self.settings)
        for key, value in overrides.items():
            if key in payload:
                payload[key] = value
        return BacktestSettings(**payload)

    def _prepare_execution_frame(
        self,
        *,
        feature_table: FeatureTable,
        data_slice: DataSlice,
        asof_timestamp: datetime,
    ) -> pd.DataFrame:
        """Build execution frame on test segment only."""

        try:
            timestamp_col = self._timestamp_column(feature_table.frame)
        except BacktestError:
            timestamp_col = self._timestamp_column(data_slice.test_df)
        asof = pd.Timestamp(parse_datetime(asof_timestamp, default_tz="UTC")).tz_convert("UTC")

        test_df = data_slice.test_df.copy()
        feature_df = feature_table.frame.copy()
        if timestamp_col not in feature_df.columns:
            raise BacktestError(f"Feature table is missing timestamp column: {timestamp_col!r}")
        for frame in (test_df, feature_df):
            frame[timestamp_col] = pd.to_datetime(frame[timestamp_col], errors="raise", utc=True)
            frame.sort_values(timestamp_col, inplace=True)

        test_df = test_df.loc[test_df[timestamp_col] <= asof].copy()
        feature_df = feature_df.loc[feature_df[timestamp_col] <= asof].copy()

        required = [column for column in OHLCV_COLUMNS if column != DEFAULT_TIMESTAMP_COLUMN]
        missing_ohlcv = [column for column in required if column not in test_df.columns and column not in feature_df.columns]
        if missing_ohlcv:
            raise BacktestError(f"Execution frame is missing OHLCV columns: {missing_ohlcv}")

        extra_columns = [column for column in feature_df.columns if column not in test_df.columns]
        merge_columns = [timestamp_col, *extra_columns]
        merged = test_df.merge(feature_df[merge_columns], on=timestamp_col, how="left", sort=True)

        for column in required:
            if column not in merged.columns and column in feature_df.columns:
                merged[column] = feature_df.set_index(timestamp_col).reindex(merged[timestamp_col])[column].to_numpy()

        for column in required:
            if column not in merged.columns:
                raise BacktestError(f"Execution frame is missing required OHLCV column: {column}")

        return merged.reset_index(drop=True)

    def _timestamp_column(self, frame: pd.DataFrame) -> str:
        """Resolve timestamp column used by backtest frame."""

        if DEFAULT_TIMESTAMP_COLUMN in frame.columns:
            return DEFAULT_TIMESTAMP_COLUMN
        if "datetime" in frame.columns:
            return "datetime"
        raise BacktestError("No timestamp column found. Expected 'timestamp' or 'datetime'.")

    def _execute_pending_entries(
        self,
        *,
        frame: pd.DataFrame,
        bar_index: int,
        strategy: CandidateStrategy,
        settings: BacktestSettings,
        sizer: Any,
        tradable: bool,
        cash: float,
        book: PositionBook,
        ledger: TradeLedger,
        pending_entries: list[PendingEntry],
        position_counter_start: int,
    ) -> tuple[list[PendingEntry], float, int]:
        """Execute due pending entries and return remaining queue."""

        row = frame.iloc[bar_index]
        timestamp = self._to_datetime(row[self._timestamp_column(frame)], field_name="timestamp")
        remaining: list[PendingEntry] = []
        position_counter = position_counter_start

        for pending in pending_entries:
            if pending.execute_bar_index != bar_index:
                remaining.append(pending)
                continue
            if not tradable:
                continue
            if not book.can_open(side=pending.side, allow_hedged=True):
                continue

            raw_entry_price = float(row["open"] if settings.execute_on == "next_open" else row["close"])
            provisional_targets = resolve_exit_targets(
                frame=frame,
                bar_index=bar_index,
                side=pending.side,
                entry_price=raw_entry_price,
                strategy_config=strategy.config,
            )
            stop_distance = (
                abs(raw_entry_price - provisional_targets.stop_price)
                if provisional_targets.stop_price is not None
                else None
            )
            mark_price = float(row["open"] if settings.execute_on == "next_open" else row["close"])
            equity = self._mark_to_market_equity(
                frame=frame,
                bar_index=bar_index,
                cash=cash,
                book=book,
                mark_price=mark_price,
            )
            sizing_ctx = PositionSizingContext(
                equity=equity,
                available_cash=cash,
                entry_price=raw_entry_price,
                leverage=settings.leverage,
                risk_fraction=settings.risk_fraction,
                min_qty=settings.min_qty,
                stop_distance=stop_distance,
            )
            qty = float(sizer.size(sizing_ctx))
            if qty <= 0:
                continue

            position_counter += 1
            position_id = f"{strategy.config.id}_p{position_counter:06d}"
            entry_fill = build_fill(
                strategy_id=strategy.config.id,
                position_id=position_id,
                timestamp=timestamp,
                bar_index=bar_index,
                side=pending.side,
                action="entry",
                qty=qty,
                raw_price=raw_entry_price,
                fee_rate=settings.fees,
                slippage_bps=settings.slippage_bps,
                reason=pending.reason,
            )
            cash -= entry_fill.fee_paid
            ledger.record_fill(entry_fill)

            resolved_targets = resolve_exit_targets(
                frame=frame,
                bar_index=bar_index,
                side=pending.side,
                entry_price=entry_fill.price,
                strategy_config=strategy.config,
            )
            timeout_bars = resolve_timeout_bars(strategy_config=strategy.config, settings=settings)
            position = Position(
                position_id=position_id,
                strategy_id=strategy.config.id,
                side=pending.side,
                entry_ts=timestamp,
                entry_bar_index=bar_index,
                entry_price=entry_fill.price,
                qty=entry_fill.qty,
                leverage=settings.leverage,
                stop_price=resolved_targets.stop_price,
                take_profit_price=resolved_targets.take_profit_price,
                timeout_bars=timeout_bars,
                max_holding_bars=timeout_bars,
                metadata={"entry_fee": entry_fill.fee_paid},
            )
            book.open(position)

        return remaining, cash, position_counter

    def _schedule_entries(
        self,
        *,
        frame: pd.DataFrame,
        bar_index: int,
        timestamp: datetime,
        signals: StrategyBarSignals,
        settings: BacktestSettings,
        tradable: bool,
        book: PositionBook,
        pending_entries: list[PendingEntry],
        closed_this_bar: bool,
    ) -> list[PendingEntry]:
        """Schedule entries from current bar signals."""

        if not tradable:
            return pending_entries
        if closed_this_bar and not settings.allow_reentry_same_bar:
            return pending_entries

        due_index = bar_index + 1
        if due_index >= len(frame):
            return pending_entries

        has_pending_long = any(item.side == "long" and item.execute_bar_index == due_index for item in pending_entries)
        has_pending_short = any(item.side == "short" and item.execute_bar_index == due_index for item in pending_entries)

        if signals.long_entry and settings.allow_long and not has_pending_long and book.can_open(side="long", allow_hedged=True):
            pending_entries.append(
                PendingEntry(
                    side="long",
                    signal_bar_index=bar_index,
                    execute_bar_index=due_index,
                    signal_timestamp=timestamp,
                    reason="signal",
                )
            )
        if signals.short_entry and settings.allow_short and not has_pending_short and book.can_open(side="short", allow_hedged=True):
            pending_entries.append(
                PendingEntry(
                    side="short",
                    signal_bar_index=bar_index,
                    execute_bar_index=due_index,
                    signal_timestamp=timestamp,
                    reason="signal",
                )
            )
        return pending_entries

    def _build_immediate_entries(
        self,
        *,
        bar_index: int,
        timestamp: datetime,
        signals: StrategyBarSignals,
        settings: BacktestSettings,
        tradable: bool,
        book: PositionBook,
        closed_this_bar: bool,
    ) -> list[PendingEntry]:
        """Build immediate-entry list used when execute_on='close'."""

        if not tradable:
            return []
        if closed_this_bar and not settings.allow_reentry_same_bar:
            return []

        entries: list[PendingEntry] = []
        if signals.long_entry and settings.allow_long and book.can_open(side="long", allow_hedged=True):
            entries.append(
                PendingEntry(
                    side="long",
                    signal_bar_index=bar_index,
                    execute_bar_index=bar_index,
                    signal_timestamp=timestamp,
                    reason="signal",
                )
            )
        if signals.short_entry and settings.allow_short and book.can_open(side="short", allow_hedged=True):
            entries.append(
                PendingEntry(
                    side="short",
                    signal_bar_index=bar_index,
                    execute_bar_index=bar_index,
                    signal_timestamp=timestamp,
                    reason="signal",
                )
            )
        return entries

    def _maybe_close_position(
        self,
        *,
        frame: pd.DataFrame,
        bar_index: int,
        timestamp: datetime,
        position: Position,
        signals: StrategyBarSignals,
        tradable: bool,
        strategy_id: str,
        settings: BacktestSettings,
        book: PositionBook,
        ledger: TradeLedger,
        cash: float,
        trade_counter: int,
    ) -> tuple[bool, float, int]:
        """Close position if one of stop/take/signal/timeout triggers."""

        row = frame.iloc[bar_index]
        bar_high = float(row["high"])
        bar_low = float(row["low"])
        bar_close = float(row["close"])

        intrabar_hit = check_intrabar_exit(
            position=position,
            bar_high=bar_high,
            bar_low=bar_low,
            priority=settings.intrabar_exit_priority,
        )
        if intrabar_hit is not None:
            cash, trade_counter = self._close_position(
                frame=frame,
                bar_index=bar_index,
                timestamp=timestamp,
                position=position,
                strategy_id=strategy_id,
                settings=settings,
                book=book,
                ledger=ledger,
                cash=cash,
                trade_counter=trade_counter,
                reason=intrabar_hit.reason,  # type: ignore[arg-type]
                raw_exit_price=intrabar_hit.exit_price,
            )
            return True, cash, trade_counter

        if position.timeout_bars is not None and position.holding_bars(bar_index) >= position.timeout_bars:
            cash, trade_counter = self._close_position(
                frame=frame,
                bar_index=bar_index,
                timestamp=timestamp,
                position=position,
                strategy_id=strategy_id,
                settings=settings,
                book=book,
                ledger=ledger,
                cash=cash,
                trade_counter=trade_counter,
                reason="timeout",
                raw_exit_price=bar_close,
            )
            return True, cash, trade_counter

        if tradable:
            should_exit = (position.side == "long" and signals.long_exit) or (position.side == "short" and signals.short_exit)
            if should_exit:
                cash, trade_counter = self._close_position(
                    frame=frame,
                    bar_index=bar_index,
                    timestamp=timestamp,
                    position=position,
                    strategy_id=strategy_id,
                    settings=settings,
                    book=book,
                    ledger=ledger,
                    cash=cash,
                    trade_counter=trade_counter,
                    reason="signal",
                    raw_exit_price=bar_close,
                )
                return True, cash, trade_counter

        return False, cash, trade_counter

    def _close_position(
        self,
        *,
        frame: pd.DataFrame,
        bar_index: int,
        timestamp: datetime,
        position: Position,
        strategy_id: str,
        settings: BacktestSettings,
        book: PositionBook,
        ledger: TradeLedger,
        cash: float,
        trade_counter: int,
        reason: ExitReason,
        raw_exit_price: float,
    ) -> tuple[float, int]:
        """Close one position and update fill + trade logs."""

        exit_fill = build_fill(
            strategy_id=strategy_id,
            position_id=position.position_id,
            timestamp=timestamp,
            bar_index=bar_index,
            side=position.side,
            action="exit",
            qty=position.qty,
            raw_price=raw_exit_price,
            fee_rate=settings.fees,
            slippage_bps=settings.slippage_bps,
            reason=reason,
        )
        ledger.record_fill(exit_fill)
        book.close(position.position_id)

        gross_pnl = (exit_fill.price - position.entry_price) * position.direction * position.qty
        entry_fee = float(position.metadata.get("entry_fee", 0.0))
        fees_paid = entry_fee + exit_fill.fee_paid
        net_pnl = gross_pnl - fees_paid
        entry_notional = abs(position.entry_price * position.qty)
        return_pct = (net_pnl / entry_notional) if entry_notional > 0 else 0.0

        cash += gross_pnl - exit_fill.fee_paid

        trade_counter += 1
        trade = TradeResult(
            trade_id=f"{strategy_id}_t{trade_counter:06d}",
            strategy_id=strategy_id,
            position_id=position.position_id,
            side=position.side,
            entry_ts=position.entry_ts,
            exit_ts=timestamp,
            entry_bar_index=position.entry_bar_index,
            exit_bar_index=bar_index,
            qty=position.qty,
            entry_px=position.entry_price,
            exit_px=exit_fill.price,
            gross_pnl=float(gross_pnl),
            net_pnl=float(net_pnl),
            return_pct=float(return_pct),
            fees_paid=float(fees_paid),
            exit_reason=reason,
            holding_bars=position.holding_bars(bar_index),
            leverage=position.leverage,
            metadata={"raw_exit_price": raw_exit_price},
        )
        ledger.record_trade(trade)
        return cash, trade_counter

    def _mark_to_market_equity(
        self,
        *,
        frame: pd.DataFrame,
        bar_index: int,
        cash: float,
        book: PositionBook,
        mark_price: float | None = None,
    ) -> float:
        """Compute equity = realized cash + unrealized PnL of open positions."""

        price = float(mark_price) if mark_price is not None else float(frame.iloc[bar_index]["close"])
        unrealized = 0.0
        for position in book.positions:
            unrealized += (price - position.entry_price) * position.direction * position.qty
        return float(cash + unrealized)

    def _to_datetime(self, value: Any, *, field_name: str) -> datetime:
        """Normalize pandas timestamp-like values to python datetime."""

        if isinstance(value, datetime):
            return value
        if hasattr(value, "to_pydatetime"):
            return value.to_pydatetime()
        raise BacktestError(f"Cannot parse datetime field {field_name!r}: {value!r}")
