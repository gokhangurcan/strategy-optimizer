"""Launch Streamlit-based research dashboard."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""

    parser = argparse.ArgumentParser(description="Run Streamlit research dashboard.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", default=8501, type=int, help="Bind port.")
    return parser


def main() -> int:
    """Start streamlit app process."""

    args = build_parser().parse_args()
    root = Path(__file__).resolve().parents[1]
    app_path = root / "ui" / "streamlit_app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.address",
        str(args.host),
        "--server.port",
        str(args.port),
    ]
    return subprocess.call(cmd, cwd=str(root))


if __name__ == "__main__":
    raise SystemExit(main())
