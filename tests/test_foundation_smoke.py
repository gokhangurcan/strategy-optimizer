"""Smoke tests for app foundation modules."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.config import LoggingConfig, RuntimeConfig, example_config
from app.exceptions import PathSafetyError
from app.logger import configure_logging, get_logger
from app.utils import fingerprint_payload, generate_id, safe_join


class FoundationSmokeTest(unittest.TestCase):
    """Validate foundation module behavior and contracts."""

    def test_example_config_contains_required_sections(self) -> None:
        """Example config should expose global foundation sections."""

        payload = example_config()
        required = {"data", "backtest", "scoring", "experiments", "cache", "storage", "logging"}
        self.assertTrue(required.issubset(set(payload.keys())))

    def test_runtime_config_accepts_legacy_evaluation_section(self) -> None:
        """`evaluation` payload should still map into scoring config."""

        payload = {
            "evaluation": {
                "weights": {"profitability": 1.0},
                "min_trade_count": 10,
                "min_profit_factor": 1.0,
                "max_drawdown": 0.5,
            }
        }
        runtime = RuntimeConfig.from_dict(payload)
        self.assertEqual(runtime.scoring.min_trade_count, 10)
        self.assertEqual(runtime.evaluation.min_trade_count, 10)

    def test_generate_id_is_deterministic_with_seed(self) -> None:
        """ID generation should be deterministic for seeded usage."""

        first = generate_id("run", random_state=7, length=8)
        second = generate_id("run", random_state=7, length=8)
        self.assertEqual(first, second)

    def test_fingerprint_payload_is_stable(self) -> None:
        """Fingerprint should be stable regardless of key order."""

        left = fingerprint_payload({"b": 2, "a": 1})
        right = fingerprint_payload({"a": 1, "b": 2})
        self.assertEqual(left, right)

    def test_safe_join_blocks_path_traversal(self) -> None:
        """Unsafe path traversal attempts should raise PathSafetyError."""

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with self.assertRaises(PathSafetyError):
                safe_join(base, "..", "outside.txt")

    def test_logging_setup_and_logger_retrieval(self) -> None:
        """Logger should configure and return namespaced logger."""

        logger = configure_logging(
            LoggingConfig(log_to_console=False, log_to_file=False),
            force=True,
        )
        child = get_logger("tests.foundation")
        logger.info("foundation smoke")
        child.info("child smoke")
        self.assertTrue(child.name.startswith("strategy_optimizer."))


if __name__ == "__main__":
    unittest.main()
