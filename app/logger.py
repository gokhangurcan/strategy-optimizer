"""Centralized logging setup for strategy optimizer."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.config import LoggingConfig
from app.constants import APP_NAME
from app.exceptions import LoggingSetupError
from app.utils import ensure_directory


def configure_logging(config: LoggingConfig | None = None, *, force: bool = False) -> logging.Logger:
    """Configure and return application root logger."""

    cfg = config or LoggingConfig()
    logger = logging.getLogger(APP_NAME)
    logger.setLevel(_parse_level(cfg.level))
    logger.propagate = False

    if logger.handlers and not force:
        return logger
    if force:
        logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if cfg.log_to_console:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if cfg.log_to_file:
        try:
            log_dir = ensure_directory(cfg.log_dir)
            file_path = Path(log_dir) / cfg.file_name
            file_handler = RotatingFileHandler(
                file_path,
                maxBytes=cfg.max_bytes,
                backupCount=cfg.backup_count,
                encoding="utf-8",
            )
        except OSError as exc:
            raise LoggingSetupError(f"Failed to initialize file logger in {cfg.log_dir!r}.") from exc

        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return namespaced logger under app root."""

    if not name:
        return logging.getLogger(APP_NAME)
    normalized = name if name.startswith(APP_NAME) else f"{APP_NAME}.{name}"
    return logging.getLogger(normalized)


def _parse_level(level: str) -> int:
    """Parse level name into logging module constant."""

    resolved = getattr(logging, level.upper(), None)
    if isinstance(resolved, int):
        return resolved
    raise LoggingSetupError(f"Invalid logging level: {level!r}")

