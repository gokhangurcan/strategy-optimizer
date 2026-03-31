"""CLI entrypoint for one pipeline cycle."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from app.container import AppContainer
from app.logger import configure_logging, get_logger


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for pipeline runner."""

    parser = argparse.ArgumentParser(description="Run one strategy optimizer cycle.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to base YAML config.")
    parser.add_argument("--override", default=None, help="Optional override YAML config.")
    return parser


def main() -> int:
    """Execute one pipeline cycle using config-driven wiring."""

    parser = build_parser()
    args = parser.parse_args()

    container = AppContainer.from_config_files(
        base_config_path=args.config,
        override_config_path=args.override,
    )
    configure_logging(container.runtime_config.logging)
    logger = get_logger(__name__)
    logger.info("Starting single optimization cycle.")
    pipeline = container.build_pipeline()
    try:
        pipeline.run_once(asof_timestamp=datetime.now(timezone.utc))
    except NotImplementedError as exc:
        logger.warning("Skeleton placeholder reached: %s", exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
