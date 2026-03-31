"""Run optimizer on a selected symbol/timeframe dataset from catalog."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.container import AppContainer
from app.data_catalog import DataCatalogService
from app.logger import configure_logging, get_logger
from app.models import OptimizationRunConfig
from app.result_queries import ResultQueryService
from app.run_manager import OptimizationRunManager
from app.utils import parse_datetime


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""

    parser = argparse.ArgumentParser(description="Run optimizer for one catalog dataset.")
    parser.add_argument("--symbol", required=True, help="Dataset symbol, e.g. XAUUSD.")
    parser.add_argument("--timeframe", required=True, help="Dataset timeframe, e.g. 30m.")
    parser.add_argument("--config", default="configs/base.yaml", help="Base YAML config path.")
    parser.add_argument("--override", default=None, help="Optional override YAML config path.")
    parser.add_argument("--data-dir", default=None, help="Dataset catalog root directory.")
    parser.add_argument("--asof", default=None, help="Optional as-of timestamp (ISO-8601).")
    parser.add_argument("--max-generations", type=int, default=1, help="Generation count.")
    parser.add_argument("--max-candidates", type=int, default=None, help="Candidate cap override.")
    parser.add_argument("--background", action="store_true", help="Run in background thread and poll.")
    parser.add_argument("--poll-interval", type=float, default=1.0, help="Polling interval in seconds.")
    parser.add_argument("--top", type=int, default=10, help="Top-N rows to print at completion.")
    return parser


def main() -> int:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    bootstrap = AppContainer.from_config_files(
        base_config_path=args.config,
        override_config_path=args.override,
    )
    configure_logging(bootstrap.runtime_config.logging)
    logger = get_logger("scripts.run_optimizer_for_dataset")

    catalog_root = args.data_dir or bootstrap.runtime_config.data.root_dir
    catalog = DataCatalogService(root_dir=catalog_root)
    datasets = catalog.refresh()
    if not datasets:
        logger.error("No datasets found under %s", Path(catalog_root).resolve())
        return 1

    try:
        dataset = catalog.get_dataset(symbol=args.symbol, timeframe=args.timeframe)
    except Exception as exc:
        logger.error("Dataset selection failed: %s", exc)
        logger.info("Available symbols: %s", ", ".join(catalog.list_available_symbols()))
        symbol_map = {
            symbol: catalog.list_available_timeframes(symbol)
            for symbol in catalog.list_available_symbols()
        }
        for symbol, timeframes in sorted(symbol_map.items()):
            logger.info("%s -> %s", symbol, ", ".join(timeframes))
        return 1

    run_config = OptimizationRunConfig(
        asof_timestamp=None if args.asof is None else parse_datetime(args.asof, default_tz="UTC"),
        max_generations=max(1, int(args.max_generations)),
        max_candidates=args.max_candidates,
    )
    manager = OptimizationRunManager(
        base_config_path=args.config,
        override_config_path=args.override,
        data_catalog=catalog,
    )

    logger.info(
        "Starting optimizer run | symbol=%s timeframe=%s dataset=%s",
        dataset.symbol,
        dataset.timeframe,
        dataset.file_path,
    )
    status = manager.start_run(
        symbol=dataset.symbol,
        timeframe=dataset.timeframe,
        run_config=run_config,
        background=args.background,
    )

    if args.background:
        last_stage = ""
        while status.status not in {"completed", "failed"}:
            if status.current_stage != last_stage:
                logger.info(
                    "run_id=%s status=%s stage=%s generation=%s tested=%s best=%.6f",
                    status.run_id,
                    status.status,
                    status.current_stage,
                    status.current_generation,
                    status.tested_strategy_count,
                    status.best_score_so_far,
                )
                last_stage = status.current_stage
            time.sleep(max(0.1, float(args.poll_interval)))
            status = manager.get_run_status(status.run_id)

    status = manager.get_run_status(status.run_id)
    logger.info(
        "Run finished | run_id=%s status=%s generation=%s tested=%s best=%.6f message=%s",
        status.run_id,
        status.status,
        status.current_generation,
        status.tested_strategy_count,
        status.best_score_so_far,
        status.message,
    )

    query = ResultQueryService(run_manager=manager)
    rows = query.get_best_strategies(
        run_id=status.run_id,
        sort_by="final_score",
        ascending=False,
        limit=max(1, int(args.top)),
    )
    if not rows:
        logger.info("No strategy rows available for run_id=%s", status.run_id)
    else:
        logger.info("Top %s strategies for run_id=%s", len(rows), status.run_id)
        for row in rows:
            logger.info(
                "#%s | %s | family=%s template=%s gen=%s score=%.6f net=%.2f pf=%.3f trades=%s",
                row.rank,
                row.strategy_id,
                row.family,
                row.template_name,
                row.generation,
                row.final_score,
                row.net_profit,
                row.profit_factor,
                row.total_trades,
            )
    return 0 if status.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
