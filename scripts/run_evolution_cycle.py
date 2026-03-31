"""CLI entrypoint: run selection + persistence + evolution cycle."""

from __future__ import annotations

import argparse

from app.main import build_orchestrator


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""

    parser = argparse.ArgumentParser(description="Run evolution cycle stages.")
    parser.add_argument("--config", default="configs/base.yaml", help="Base YAML config path.")
    parser.add_argument("--override", default=None, help="Optional override YAML config path.")
    parser.add_argument("--asof", default=None, help="Optional asof timestamp (ISO-8601).")
    return parser


def main() -> int:
    """Execute evolution-cycle pipeline with prerequisite stages."""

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
        orchestrator.run_save_results(state)
        orchestrator.run_evolution(state)
        orchestrator.run_new_population(state)
    except Exception:
        orchestrator.logger.exception("Evolution cycle run failed.")
        return 1
    orchestrator.logger.info("Evolution cycle run completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
