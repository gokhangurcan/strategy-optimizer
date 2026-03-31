"""CLI entrypoint: run regime detection and active-pool update stages."""

from __future__ import annotations

import argparse

from app.main import build_orchestrator


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""

    parser = argparse.ArgumentParser(description="Run regime update stages.")
    parser.add_argument("--config", default="configs/base.yaml", help="Base YAML config path.")
    parser.add_argument("--override", default=None, help="Optional override YAML config path.")
    parser.add_argument("--asof", default=None, help="Optional asof timestamp (ISO-8601).")
    return parser


def main() -> int:
    """Execute regime update stages with prerequisite steps."""

    args = build_parser().parse_args()
    orchestrator = build_orchestrator(config_path=args.config, override_path=args.override)
    state = orchestrator.create_state(asof_timestamp=args.asof)
    try:
        orchestrator.run_data_loading(state)
        orchestrator.run_data_clean_validate(state)
        orchestrator.run_segmentation(state)
        orchestrator.run_feature_build(state)
        orchestrator.run_strategy_generation(state)
        orchestrator.run_filtering(state)
        orchestrator.run_backtest_batch(state)
        orchestrator.run_evaluation(state)
        orchestrator.run_quality_filters(state)
        orchestrator.run_selection(state)
        orchestrator.run_regime_update(state)
        orchestrator.run_active_pool_update(state)
    except Exception:
        orchestrator.logger.exception("Regime update run failed.")
        return 1
    orchestrator.logger.info("Regime update run completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
