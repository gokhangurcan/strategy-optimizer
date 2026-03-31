"""CLI entrypoint for walk-forward workflow."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from app.container import AppContainer
from app.logger import configure_logging, get_logger
from walkforward.workflow import WalkForwardWorkflow


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for walk-forward runner."""

    parser = argparse.ArgumentParser(description="Run walk-forward strategy research.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to base YAML config.")
    parser.add_argument("--override", default="configs/walkforward.yaml", help="Walk-forward override YAML.")
    return parser


def main() -> int:
    """Execute walk-forward workflow."""

    parser = build_parser()
    args = parser.parse_args()

    container = AppContainer.from_config_files(
        base_config_path=args.config,
        override_config_path=args.override,
    )
    configure_logging(container.runtime_config.logging)
    logger = get_logger(__name__)
    logger.info("Starting walk-forward workflow.")
    pipeline = container.build_pipeline()
    workflow = WalkForwardWorkflow(data_service=pipeline.data_service, pipeline=pipeline)

    report = workflow.run_with_report(
        asof_timestamp=datetime.now(timezone.utc),
        train_bars=container.runtime_config.walkforward.train_bars,
        test_bars=container.runtime_config.walkforward.test_bars,
        step_bars=container.runtime_config.walkforward.step_bars,
        folds=container.runtime_config.walkforward.folds,
    )
    if report.report.summary is not None:
        summary = report.report.summary
        logger.info(
            "Walk-forward summary | folds=%s avg_oos=%.6f cumulative_oos=%.6f positive_ratio=%.3f",
            summary.fold_count,
            summary.avg_oos_return,
            summary.cumulative_oos_return,
            summary.positive_oos_ratio,
        )
    else:
        logger.info("Walk-forward completed with no eligible folds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
