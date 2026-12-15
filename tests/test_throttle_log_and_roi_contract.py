"""P2 regressions: throttled failure logging and ROI config contract."""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from unittest import mock

from zzz_auction import issue_export
from zzz_auction import throttle_log

REPO_ROOT = Path(__file__).resolve().parents[1]
ROI_CONFIG_PATH = REPO_ROOT / "data" / "roi_config.json"


class _FakeLogBuffer:
    def __init__(self) -> None:
        self.entries: list[tuple[str, str, str]] = []

    def append(self, tag: str, message: str, level: str = "INFO", ts=None) -> None:
        self.entries.append((tag, message, level))


class ThrottledLogTests(unittest.TestCase):
    def setUp(self) -> None:
        throttle_log.reset_throttled_logs()

    def tearDown(self) -> None:
        throttle_log.reset_throttled_logs()

    def test_throttles_with_suppressed_count_and_preserves_failure_count(self) -> None:
        fake = _FakeLogBuffer()
        with mock.patch.object(issue_export, "LOG_BUFFER", fake):
            self.assertTrue(
                throttle_log.log_throttled("VISION", "k", "boom", now=100.0)
            )
            self.assertFalse(
                throttle_log.log_throttled("VISION", "k", "boom", now=101.0)
            )
            self.assertFalse(
                throttle_log.log_throttled("VISION", "k", "boom", now=105.0)
            )
            self.assertTrue(
                throttle_log.log_throttled("VISION", "k", "boom", now=110.0)
            )
            self.assertTrue(
                throttle_log.log_throttled("VISION", "other", "bad", now=101.0)
            )

        self.assertEqual(len(fake.entries), 3)
        self.assertEqual(fake.entries[0], ("VISION", "boom", "WARN"))
        self.assertIn("此前限频抑制 2 次", fake.entries[1][1])
        self.assertEqual(fake.entries[2][1], "bad")
        self.assertEqual(throttle_log.get_failure_count("k"), 4)
        self.assertEqual(throttle_log.get_failure_count("other"), 1)
        self.assertEqual(throttle_log.get_failure_counts(), {"k": 4, "other": 1})

    def test_log_buffer_failure_falls_back_to_safe_return(self) -> None:
        class _BrokenBuffer:
            def append(self, *args, **kwargs):
                raise RuntimeError("buffer unavailable")

        with (
            mock.patch.object(issue_export, "LOG_BUFFER", _BrokenBuffer()),
            self.assertLogs("zzz_auction.vision", level="WARNING"),
        ):
            self.assertTrue(
                throttle_log.log_throttled("VISION", "broken", "oops", now=200.0)
            )
        self.assertEqual(throttle_log.get_failure_count("broken"), 1)

    def test_no_silent_except_pass_in_hot_paths(self) -> None:
        for relative in ("src/zzz_auction/vision.py", "src/zzz_auction/overlay.py"):
            path = REPO_ROOT / relative
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            offenders = []
            for node in ast.walk(tree):
                if not isinstance(node, ast.ExceptHandler):
                    continue
                if node.body and all(isinstance(stmt, ast.Pass) for stmt in node.body):
                    offenders.append(node.lineno)
            self.assertEqual(offenders, [], f"{relative} still has silent except: pass")


class RoiConfigContractTests(unittest.TestCase):
    LEGACY_UNREFERENCED = {
        "version",
        "canonical_resolution",
        "scale_1080p",
        "rois.header.round_label",
        "rois.economy.early_bid_button",
        "rois.clue_cards.public_clue_text",
        "rois.final_auction.ranks",
        "rois.debrief.winner_avatar",
    }
    EXPECTED_P1_ROIS = {
        ("rois", "economy", "early_bid_cost"): [435, 648, 535, 682],
        ("rois", "left_players", "p1_trait_badge"): [12, 170, 115, 198],
    }

    def setUp(self) -> None:
        self.cfg = json.loads(ROI_CONFIG_PATH.read_text(encoding="utf-8"))
        self.src_text = "\n".join(
            path.read_text(encoding="utf-8")
            for path in sorted((REPO_ROOT / "src" / "zzz_auction").glob("*.py"))
        )

    def _leaf(self, path: tuple[str, ...]):
        node = self.cfg
        for key in path:
            node = node[key]
        return node

    def test_redundant_legacy_keys_are_removed(self) -> None:
        self.assertNotIn("x_range", self.cfg["board_grid"])
        self.assertNotIn("y_range", self.cfg["board_grid"])
        self.assertNotIn("ref_estimate", self.cfg["rois"])
        self.assertNotIn("clue_drawer", self.cfg["rois"])
        self.assertEqual(self.cfg["board_grid"], {"cols": 12, "rows": 10})

    def test_p1_roi_keys_exist_and_are_referenced_by_vision(self) -> None:
        vision_text = (REPO_ROOT / "src" / "zzz_auction" / "vision.py").read_text(
            encoding="utf-8"
        )
        for path, expected in self.EXPECTED_P1_ROIS.items():
            with self.subTest(path=path):
                self.assertEqual(self._leaf(path), expected)
                self.assertIn(f'"{path[-1]}"', vision_text)

    def test_every_config_key_is_referenced_or_explicitly_legacy(self) -> None:
        unreferenced = set()

        def walk(node, path=()):
            for key, value in node.items():
                child = path + (key,)
                if isinstance(value, dict):
                    walk(value, child)
                else:
                    dotted = ".".join(child)
                    if (
                        f'"{key}"' not in self.src_text
                        and f"'{key}'" not in self.src_text
                        and not key.isdigit()
                    ):
                        unreferenced.add(dotted)

        walk(self.cfg)
        self.assertEqual(unreferenced - self.LEGACY_UNREFERENCED, set())


if __name__ == "__main__":
    unittest.main()
