"""CLI entrypoint: run full 16-stage orchestration pipeline."""

from __future__ import annotations

import argparse

from app.main import build_orchestrator


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""

    parser = argparse.ArgumentParser(description="Run full strategy optimizer pipeline.")
    parser.add_argument("--config", default="configs/base.yaml", help="Base YAML config path.")
    parser.add_argument("--override", default=None, help="Optional override YAML config path.")
    parser.add_argument("--asof", default=None, help="Optional asof timestamp (ISO-8601).")
    return parser


def main() -> int:
    """Execute full end-to-end orchestration."""

    args = build_parser().parse_args()
    orchestrator = build_orchestrator(config_path=args.config, override_path=args.override)
    state = orchestrator.create_state(asof_timestamp=args.asof)
    try:
        orchestrator.run_full_pipeline(state)
    except Exception:
        orchestrator.logger.exception("Full pipeline run failed.")
        return 1
    orchestrator.logger.info("Full pipeline run completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
