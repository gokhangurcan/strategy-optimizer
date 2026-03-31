"""Strategy detail query service for reports and chart overlays."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from statistics import mean
from typing import Any

from app.exceptions import DataLayerError
from app.models import (
    ChartOverlayTrade,
    StrategyDetailView,
    StrategySummaryReport,
    TradeReportRow,
)
from app.run_manager import OptimizationRunManager
from app.state import OptimizationRunState, StrategyRunArtifact


@dataclass(slots=True)
class StrategyDetailService:
    """Fetch strategy-level detail payloads for UI detail views."""

    run_manager: OptimizationRunManager

    def get_strategy_detail(
        self,
        strategy_id: str,
        *,
        run_id: str | None = None,
        lookback_bars: int = 500,
    ) -> StrategyDetailView:
        """Return merged strategy config, metrics, lineage, trades and chart data."""

        run_state, artifact = self._resolve_strategy(strategy_id=strategy_id, run_id=run_id)
        trade_rows = self._build_trade_rows(artifact)
        bars, overlays = self._build_chart_payload(run_state=run_state, trade_rows=trade_rows, lookback_bars=lookback_bars)
        metrics = self._aggregate_metrics(artifact)
        scoring = self._aggregate_component_scores(artifact)
        final_score = self._mean([float(item.score_card.final_score) for item in artifact.evaluations])

        config_payload = asdict(artifact.strategy.config)
        created_at = config_payload.get("created_at")
        if isinstance(created_at, datetime):
            config_payload["created_at"] = created_at.isoformat()

        rules = {
            "direction_rules": config_payload.get("direction_rules", {}),
            "entry_rules": config_payload.get("entry_rules", {}),
            "filter_rules": config_payload.get("filter_rules", {}),
            "stop_rule": config_payload.get("stop_rule", {}),
            "take_profit_rule": config_payload.get("take_profit_rule", {}),
        }

        summary = StrategySummaryReport(
            strategy_id=artifact.strategy_id,
            symbol=artifact.symbol,
            timeframe=artifact.timeframe,
            generation=artifact.generation,
            final_score=final_score,
            metrics=dict(metrics),
            score_components=dict(scoring),
            quality_reasons=self._quality_reasons(artifact),
        )

        return StrategyDetailView(
            strategy_id=artifact.strategy_id,
            symbol=artifact.symbol,
            timeframe=artifact.timeframe,
            generation=artifact.generation,
            family=artifact.strategy.config.family,
            template_name=artifact.strategy.config.template_name,
            status=artifact.status,
            final_score=final_score,
            config=config_payload,
            params=dict(artifact.strategy.config.params),
            rules=rules,
            scoring_breakdown=scoring,
            evaluation_metrics=metrics,
            lineage=list(artifact.strategy.lineage),
            trade_log=trade_rows,
            chart_bars=bars,
            chart_trades=overlays,
            summary_report=summary,
            diagnostics={
                "run_id": run_state.status.run_id,
                "dataset_path": run_state.dataset.file_path,
                "selection_tags": list(artifact.selection_tags),
                "ranking_score": artifact.ranking_score,
                "regime_fit_score": artifact.regime_fit_score,
                "evaluation_count": len(artifact.evaluations),
                "backtest_count": len(artifact.backtests),
                "latest_regime": run_state.latest_regime,
            },
        )

    def get_strategy_trade_log(
        self,
        strategy_id: str,
        *,
        run_id: str | None = None,
    ) -> list[TradeReportRow]:
        """Return normalized trade log rows for one strategy."""

        _, artifact = self._resolve_strategy(strategy_id=strategy_id, run_id=run_id)
        return self._build_trade_rows(artifact)

    def get_strategy_chart_data(
        self,
        strategy_id: str,
        *,
        run_id: str | None = None,
        lookback_bars: int = 500,
    ) -> tuple[list[dict[str, Any]], list[ChartOverlayTrade]]:
        """Return chart bars and trade overlays for selected strategy."""

        run_state, artifact = self._resolve_strategy(strategy_id=strategy_id, run_id=run_id)
        trade_rows = self._build_trade_rows(artifact)
        return self._build_chart_payload(run_state=run_state, trade_rows=trade_rows, lookback_bars=lookback_bars)

    def get_strategy_report(
        self,
        strategy_id: str,
        *,
        run_id: str | None = None,
    ) -> StrategySummaryReport:
        """Return compact summary report for one strategy."""

        _, artifact = self._resolve_strategy(strategy_id=strategy_id, run_id=run_id)
        return StrategySummaryReport(
            strategy_id=artifact.strategy_id,
            symbol=artifact.symbol,
            timeframe=artifact.timeframe,
            generation=artifact.generation,
            final_score=self._mean([float(item.score_card.final_score) for item in artifact.evaluations]),
            metrics=self._aggregate_metrics(artifact),
            score_components=self._aggregate_component_scores(artifact),
            quality_reasons=self._quality_reasons(artifact),
        )

    def _resolve_strategy(
        self,
        *,
        strategy_id: str,
        run_id: str | None,
    ) -> tuple[OptimizationRunState, StrategyRunArtifact]:
        """Resolve strategy artifact from run registry."""

        resolved = self.run_manager.state_registry.find_strategy(strategy_id=strategy_id, run_id=run_id)
        if resolved is None:
            raise DataLayerError(f"Strategy not found: strategy_id={strategy_id!r}, run_id={run_id!r}")
        return resolved

    def _build_trade_rows(self, artifact: StrategyRunArtifact) -> list[TradeReportRow]:
        """Flatten and normalize trade logs across folds."""

        out: list[TradeReportRow] = []
        for backtest in sorted(artifact.backtests, key=lambda item: item.fold_id):
            for trade in backtest.trade_log:
                out.append(
                    TradeReportRow(
                        fold_id=backtest.fold_id,
                        trade_id=trade.trade_id,
                        side=trade.side,
                        entry_ts=trade.entry_ts,
                        exit_ts=trade.exit_ts,
                        entry_px=float(trade.entry_px),
                        exit_px=float(trade.exit_px),
                        net_pnl=float(trade.net_pnl),
                        return_pct=float(trade.return_pct),
                        exit_reason=str(trade.exit_reason),
                        holding_bars=int(trade.holding_bars),
                        stop_price=self._metadata_float(trade.metadata, "stop_price"),
                        take_profit_price=self._metadata_float(trade.metadata, "take_profit_price"),
                        regime_at_entry=self._metadata_str(trade.metadata, "regime_at_entry"),
                        rule_trigger_summary=self._metadata_str(trade.metadata, "rule_trigger_summary"),
                    )
                )
        out.sort(key=lambda item: (item.entry_ts, item.trade_id))
        return out

    def _build_chart_payload(
        self,
        *,
        run_state: OptimizationRunState,
        trade_rows: list[TradeReportRow],
        lookback_bars: int,
    ) -> tuple[list[dict[str, Any]], list[ChartOverlayTrade]]:
        """Build compact OHLCV bars and trade overlays for chart panel."""

        bars: list[dict[str, Any]] = []
        with run_state.lock:
            frame = None if run_state.cleaned_frame is None else run_state.cleaned_frame.copy()
        if frame is not None and len(frame) > 0:
            frame = frame.sort_values("timestamp")
            if lookback_bars > 0:
                frame = frame.tail(int(lookback_bars))
            for _, row in frame.iterrows():
                ts = row["timestamp"]
                if hasattr(ts, "to_pydatetime"):
                    ts = ts.to_pydatetime()
                bars.append(
                    {
                        "timestamp": ts.isoformat() if isinstance(ts, datetime) else str(ts),
                        "open": float(row["open"]),
                        "high": float(row["high"]),
                        "low": float(row["low"]),
                        "close": float(row["close"]),
                        "volume": float(row["volume"]),
                    }
                )

        overlays = [
            ChartOverlayTrade(
                trade_id=item.trade_id,
                side=item.side,
                entry_ts=item.entry_ts,
                exit_ts=item.exit_ts,
                entry_px=item.entry_px,
                exit_px=item.exit_px,
                net_pnl=item.net_pnl,
                stop_price=item.stop_price,
                take_profit_price=item.take_profit_price,
            )
            for item in trade_rows
        ]
        return bars, overlays

    def _aggregate_metrics(self, artifact: StrategyRunArtifact) -> dict[str, float]:
        """Aggregate evaluation metrics for strategy report."""

        metrics = [item.metrics for item in artifact.evaluations]
        return {
            "net_profit": float(sum(float(item.net_profit) for item in metrics)),
            "total_return": self._mean([float(item.total_return) for item in metrics]),
            "profit_factor": self._mean([float(item.profit_factor) for item in metrics]),
            "expectancy": self._mean([float(item.expectancy) for item in metrics]),
            "win_rate": self._mean([float(item.win_rate) for item in metrics]),
            "avg_trade": self._mean([float(item.average_trade) for item in metrics]),
            "max_drawdown": max([float(item.max_drawdown) for item in metrics], default=0.0),
            "recovery_factor": self._mean([float(item.recovery_factor) for item in metrics]),
            "total_trades": float(sum(int(item.total_trades) for item in metrics)),
        }

    def _aggregate_component_scores(self, artifact: StrategyRunArtifact) -> dict[str, float]:
        """Aggregate score components key-by-key."""

        bucket: dict[str, list[float]] = {}
        for evaluation in artifact.evaluations:
            for key, value in evaluation.score_card.component_scores.items():
                bucket.setdefault(key, []).append(float(value))
        return {key: self._mean(values) for key, values in sorted(bucket.items())}

    def _quality_reasons(self, artifact: StrategyRunArtifact) -> list[str]:
        """Collect unique quality-filter reasons."""

        out: list[str] = []
        seen: set[str] = set()
        for evaluation in artifact.evaluations:
            for reason in evaluation.quality_filter.reasons:
                if reason in seen:
                    continue
                seen.add(reason)
                out.append(reason)
        return out

    def _mean(self, values: list[float]) -> float:
        """Arithmetic mean helper with empty fallback."""

        return float(mean(values)) if values else 0.0

    def _metadata_float(self, payload: dict[str, Any], key: str) -> float | None:
        """Read optional float field from metadata payload."""

        value = payload.get(key)
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _metadata_str(self, payload: dict[str, Any], key: str) -> str | None:
        """Read optional string field from metadata payload."""

        value = payload.get(key)
        if value is None:
            return None
        return str(value)
