"""Reusable utility helpers for datetime, paths, IDs, and fingerprints."""

from __future__ import annotations

import hashlib
import json
import random
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from app.constants import DEFAULT_TIMEZONE
from app.exceptions import PathSafetyError, SerializationError
from app.types import PathLike


def parse_datetime(value: datetime | str, default_tz: str = DEFAULT_TIMEZONE) -> datetime:
    """Parse datetime input and return timezone-aware datetime."""

    if isinstance(value, datetime):
        return _ensure_tz(value, default_tz=default_tz)

    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Invalid datetime format: {value!r}") from exc

    return _ensure_tz(parsed, default_tz=default_tz)


def to_utc(value: datetime | str, default_tz: str = DEFAULT_TIMEZONE) -> datetime:
    """Convert datetime input to UTC timezone."""

    parsed = parse_datetime(value, default_tz=default_tz)
    return parsed.astimezone(timezone.utc)


def utc_now() -> datetime:
    """Return current UTC timestamp as timezone-aware datetime."""

    return datetime.now(timezone.utc)


def ensure_directory(path: PathLike) -> Path:
    """Create directory if missing and return resolved path."""

    target = Path(path).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    return target.resolve()


def safe_join(base_dir: PathLike, *parts: str, create_parent: bool = False) -> Path:
    """Safely build path under `base_dir` and reject path traversal."""

    base = Path(base_dir).expanduser().resolve()
    candidate = base.joinpath(*parts).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise PathSafetyError(f"Unsafe path outside base directory: {candidate}") from exc

    if create_parent:
        candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


def generate_id(
    prefix: str,
    *,
    random_state: int | None = None,
    length: int = 10,
) -> str:
    """Generate reusable ID; deterministic when `random_state` is provided."""

    if length <= 0:
        raise ValueError("`length` must be positive.")

    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    if random_state is not None:
        rng = random.Random(random_state)
        suffix = "".join(rng.choice(alphabet) for _ in range(length))
    else:
        suffix = uuid.uuid4().hex[:length]
    return f"{prefix}_{suffix}"


def hash_text(text: str, algorithm: str = "sha256") -> str:
    """Hash text into hex digest using selected algorithm."""

    try:
        hasher = hashlib.new(algorithm)
    except ValueError as exc:
        raise ValueError(f"Unsupported hash algorithm: {algorithm}") from exc

    hasher.update(text.encode("utf-8"))
    return hasher.hexdigest()


def fingerprint_payload(payload: Mapping[str, Any], algorithm: str = "sha256") -> str:
    """Create deterministic fingerprint for structured payloads."""

    try:
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            default=_json_default,
        )
    except TypeError as exc:
        raise SerializationError("Payload is not JSON serializable.") from exc
    return hash_text(encoded, algorithm=algorithm)


_PLACEHOLDER_PATTERN = re.compile(r"\{([a-zA-Z0-9_]+)\}")


def make_feature_token(value: Any) -> str:
    """Convert runtime value into deterministic feature-token representation."""

    if isinstance(value, str):
        return value.lower()
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:g}".replace(".", "p").replace("-", "m")
    return str(value)


def render_param_template(template: str, params: Mapping[str, Any] | None) -> str:
    """Render `{param}` placeholders using strategy parameter values."""

    if not template or "{" not in template or "}" not in template:
        return template
    if not params:
        return template

    missing = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal missing
        key = match.group(1)
        if key not in params:
            missing = True
            return match.group(0)
        return make_feature_token(params[key])

    rendered = _PLACEHOLDER_PATTERN.sub(_replace, template)
    return template if missing else rendered


def _ensure_tz(value: datetime, default_tz: str) -> datetime:
    """Attach timezone when missing and normalize to explicit timezone-aware value."""

    if value.tzinfo is not None:
        return value
    return value.replace(tzinfo=ZoneInfo(default_tz))


def _json_default(value: Any) -> str:
    """JSON serializer for non-primitive types used in configuration payloads."""

    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported type for serialization: {type(value)!r}")
