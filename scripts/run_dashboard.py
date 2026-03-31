"""CLI entrypoint for local dashboard server."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.container import AppContainer
from app.logger import configure_logging
from dashboard import DashboardJobManager, DashboardServer


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""

    parser = argparse.ArgumentParser(description="Run local strategy optimizer dashboard.")
    parser.add_argument("--config", default="configs/base.yaml", help="Base YAML config path.")
    parser.add_argument("--override", default=None, help="Optional override YAML config path.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", default=8765, type=int, help="Bind port.")
    return parser


def main() -> int:
    """Start dashboard server."""

    args = build_parser().parse_args()
    container = AppContainer.from_config_files(
        base_config_path=args.config,
        override_config_path=args.override,
    )
    configure_logging(container.runtime_config.logging)

    manager = DashboardJobManager(
        base_config_path=args.config,
        override_config_path=args.override,
    )
    server = DashboardServer(manager=manager, host=args.host, port=args.port)
    try:
        server.serve_forever()
        return 0
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
