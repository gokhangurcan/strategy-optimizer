"""Local HTTP server exposing dashboard UI and JSON APIs."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from app.logger import get_logger
from dashboard.models import DashboardJobConfig
from dashboard.service import DashboardJobManager


@dataclass(slots=True)
class DashboardServer:
    """Serve local dashboard UI and APIs."""

    manager: DashboardJobManager
    host: str = "127.0.0.1"
    port: int = 8765
    _logger: Any = field(default=None, init=False, repr=False)
    _static_root: Path = field(default=Path("."), init=False, repr=False)

    def __post_init__(self) -> None:
        """Prepare static asset root."""

        self._logger = get_logger("dashboard.server")
        self._static_root = Path(__file__).with_name("static").resolve()

    def serve_forever(self) -> None:
        """Start HTTP server and block until interrupted."""

        handler = self._build_handler()
        httpd = ThreadingHTTPServer((self.host, self.port), handler)
        self._logger.info("Dashboard server listening at http://%s:%s", self.host, self.port)
        self._logger.info("Dashboard server is blocking in foreground. Press Ctrl+C to stop.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            self._logger.info("Dashboard server shutdown requested (KeyboardInterrupt / Ctrl+C).")
        finally:
            httpd.server_close()

    def _build_handler(self):  # noqa: ANN202
        """Build request handler bound to this server instance."""

        manager = self.manager
        static_root = self._static_root
        logger = self._logger

        class DashboardRequestHandler(BaseHTTPRequestHandler):
            """Simple JSON + static file handler."""

            server_version = "StrategyDashboard/0.1"

            def do_GET(self) -> None:  # noqa: N802
                """Handle GET routes."""

                parsed = urlparse(self.path)
                if parsed.path == "/":
                    self._serve_static("index.html", content_type="text/html; charset=utf-8")
                    return
                if parsed.path.startswith("/static/"):
                    relative = parsed.path.replace("/static/", "", 1)
                    self._serve_static(relative, content_type=_content_type(relative))
                    return
                if parsed.path == "/api/jobs":
                    self._send_json(
                        HTTPStatus.OK,
                        {"jobs": [item.to_dict() for item in manager.list_jobs()]},
                    )
                    return
                if parsed.path == "/api/data-files":
                    self._send_json(HTTPStatus.OK, {"files": manager.list_data_files()})
                    return

                segments = [item for item in parsed.path.split("/") if item]
                if len(segments) == 3 and segments[:2] == ["api", "jobs"]:
                    job = manager.get_job(segments[2])
                    if job is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "job_not_found"})
                        return
                    self._send_json(HTTPStatus.OK, job.to_dict())
                    return
                if len(segments) == 5 and segments[:2] == ["api", "jobs"] and segments[3] == "strategies":
                    detail = manager.get_strategy_detail(segments[2], segments[4])
                    if detail is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "strategy_not_found"})
                        return
                    self._send_json(HTTPStatus.OK, detail.to_dict())
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found"})

            def do_POST(self) -> None:  # noqa: N802
                """Handle POST routes."""

                parsed = urlparse(self.path)
                if parsed.path == "/api/jobs":
                    try:
                        payload = self._read_json_body()
                    except Exception as exc:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "invalid_json", "detail": str(exc)},
                        )
                        return
                    try:
                        source_path = str(payload.get("source_path", "")).strip()
                        source_type = str(payload.get("source_type", "csv")).strip().lower() or "csv"
                        max_cycles_raw = payload.get("max_cycles", None)
                        if max_cycles_raw in (None, "", 0, "0"):
                            max_cycles: int | None = None
                        else:
                            parsed_max_cycles = int(max_cycles_raw)
                            max_cycles = None if parsed_max_cycles <= 0 else parsed_max_cycles
                        config = DashboardJobConfig(
                            source_path=source_path,
                            source_type=source_type,
                            symbol=str(payload.get("symbol", "XAUUSD")).upper(),
                            timeframe=str(payload.get("timeframe", "30m")).lower(),
                            asof_timestamp=None,
                            cycle_interval_seconds=float(payload.get("cycle_interval_seconds", 1.0)),
                            max_cycles=max_cycles,
                            max_candidates=None,
                            max_no_new_candidate_cycles=3,
                        )
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_payload", "detail": str(exc)})
                        return

                    job = manager.start_job(config)
                    logger.info(
                        "Dashboard job created | job_id=%s symbol=%s timeframe=%s run_mode=%s max_cycles=%s max_candidates=%s",
                        job.job_id,
                        config.symbol,
                        config.timeframe,
                        "infinite" if config.max_cycles is None or int(config.max_cycles) <= 0 else "finite",
                        config.max_cycles,
                        config.max_candidates,
                    )
                    self._send_json(HTTPStatus.CREATED, {"job_id": job.job_id})
                    return

                segments = [item for item in parsed.path.split("/") if item]
                if len(segments) == 4 and segments[:2] == ["api", "jobs"] and segments[3] == "stop":
                    ok = manager.stop_job(segments[2])
                    if not ok:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "job_not_found"})
                        return
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found"})

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
                """Route request logs through application logger."""

                logger.debug("HTTP %s", format % args)

            def _serve_static(self, relative_path: str, *, content_type: str) -> None:
                """Serve static dashboard asset."""

                target = (static_root / relative_path).resolve()
                if static_root not in target.parents and target != static_root:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden"})
                    return
                if not target.exists() or not target.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "asset_not_found"})
                    return

                payload = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _read_json_body(self) -> dict[str, Any]:
                """Read JSON request body with empty-object fallback."""

                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                if not raw:
                    return {}
                return json.loads(raw.decode("utf-8"))

            def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
                """Serialize and write JSON response."""

                safe_payload = _sanitize_json_payload(payload)
                body = json.dumps(safe_payload, ensure_ascii=True, default=_json_default, allow_nan=False).encode(
                    "utf-8"
                )
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return DashboardRequestHandler


def _json_default(value: Any) -> str:
    """Serialize datetimes in JSON responses."""

    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _content_type(path: str) -> str:
    """Resolve content type for a static asset."""

    suffix = Path(path).suffix.lower()
    if suffix == ".css":
        return "text/css; charset=utf-8"
    if suffix == ".js":
        return "application/javascript; charset=utf-8"
    return "text/plain; charset=utf-8"


def _sanitize_json_payload(value: Any) -> Any:
    """Recursively sanitize non-finite numeric values for strict JSON output."""

    if isinstance(value, float):
        return value if math.isfinite(value) else 0.0
    if isinstance(value, dict):
        return {str(key): _sanitize_json_payload(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_payload(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_json_payload(item) for item in value]
    return value


def _discover_data_files() -> list[dict[str, str]]:
    """Return local CSV/Parquet files under the `data` directory."""

    root = Path("data")
    if not root.exists():
        return []
    files = sorted(root.rglob("*.csv")) + sorted(root.rglob("*.parquet"))
    return [
        {
            "path": str(item).replace("\\", "/"),
            "type": item.suffix.replace(".", "").lower(),
        }
        for item in files
        if item.is_file()
    ]
