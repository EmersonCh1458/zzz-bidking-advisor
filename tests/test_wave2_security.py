"""Wave 2 Task 3 security / pairing / redaction / QR regression tests.

Covers the Direction B (LAN hardening) and Direction D-Part-2 (log redaction,
offline QR, state-version gated redraws) deliverables.  No network access is
performed anywhere in this module: FastAPI's ``TestClient`` talks to the app
object in-process.
"""

import json
import tempfile
import threading
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from zzz_auction import config
from zzz_auction import server
from zzz_auction.issue_export import (
    LOG_BUFFER,
    LogEntry,
    RollingLogBuffer,
    export_issue_bundle,
    redact_text,
)

LOOPBACK = ("127.0.0.1", 50000)
LAN_CLIENT = ("192.168.1.50", 50000)


class _StubEngine:
    """Minimal engine surface used by ``GET /api/state``."""

    def __init__(self, version: int = 7) -> None:
        self._snapshot_lock = threading.Lock()
        self._state_snapshot = {
            "screen_type": "idle",
            "in_auction": False,
            "round_num": 0,
        }
        self._pred_snapshot = None
        self._advice_snapshot = {}
        self._jev_snapshot = None
        self._state_version = version
        self._meta_cache = {"quality_labels": []}
        self.catalog = types.SimpleNamespace(venue="大众")
        self.worker = types.SimpleNamespace(
            running=False,
            monitor_index=1,
            interval_sec=0.9,
            frame_count=0,
            processed_frames=0,
            dropped_frames=0,
            last_capture_ms=0.0,
            last_frame_age_ms=0.0,
            last_error=None,
        )
        self._last_update_ms = 0.0
        self.last_predict_ms = 0.0
        self._last_advice_ms = 0.0
        self._last_total_ms = 0.0
        self._last_ocr_stats = {}
        self._last_fast_final = False
        self.tracker = types.SimpleNamespace(last_final_parse_ms=0.0)


# ---------------------------------------------------------------------------
# 1. Config strict validation
# ---------------------------------------------------------------------------


class ConfigValidationTests(unittest.TestCase):
    def test_string_false_is_rejected_for_lan_access(self):
        cfg = config._merge(config.DEFAULT_CONFIG, {"lan_access": "false"})
        self.assertIs(cfg["lan_access"], True)  # default is True, string is invalid

    def test_non_bool_lan_pairing_required_rejected(self):
        cfg = config._merge(config.DEFAULT_CONFIG, {"lan_pairing_required": "true"})
        self.assertIs(cfg["lan_pairing_required"], False)
        cfg = config._merge(config.DEFAULT_CONFIG, {"lan_pairing_required": 1})
        self.assertIs(cfg["lan_pairing_required"], False)

    def test_int_like_bool_rejected_for_numbers(self):
        cfg = config._merge(config.DEFAULT_CONFIG, {"opacity": True})
        self.assertEqual(cfg["opacity"], config.DEFAULT_CONFIG["opacity"])
        cfg = config._merge(config.DEFAULT_CONFIG, {"height": False})
        self.assertEqual(cfg["height"], config.DEFAULT_CONFIG["height"])

    def test_opacity_range(self):
        self.assertEqual(
            config._merge(config.DEFAULT_CONFIG, {"opacity": 60})["opacity"], 60
        )
        for bad in (10, 101, "60", 60.5):
            cfg = config._merge(config.DEFAULT_CONFIG, {"opacity": bad})
            self.assertEqual(
                cfg["opacity"],
                config.DEFAULT_CONFIG["opacity"],
                msg=f"opacity={bad!r} should fall back",
            )

    def test_display_mode_enum(self):
        self.assertEqual(
            config._merge(config.DEFAULT_CONFIG, {"display_mode": "dual"})[
                "display_mode"
            ],
            "dual",
        )
        for bad in ("triple", "SINGLE", None):
            cfg = config._merge(config.DEFAULT_CONFIG, {"display_mode": bad})
            self.assertEqual(cfg["display_mode"], config.DEFAULT_CONFIG["display_mode"])

    def test_pos_validation(self):
        self.assertEqual(
            config._merge(config.DEFAULT_CONFIG, {"pos": [10, 20]})["pos"], [10, 20]
        )
        self.assertEqual(
            config._merge(config.DEFAULT_CONFIG, {"pos": (1.5, -3)})["pos"], [1.5, -3]
        )
        for bad in ([True, 1], [1], "10,20", {"x": 1}):
            cfg = config._merge(config.DEFAULT_CONFIG, {"pos": bad})
            self.assertIsNone(cfg["pos"], msg=f"pos={bad!r} should fall back")

    def test_hotkeys_validation(self):
        cfg = config._merge(
            config.DEFAULT_CONFIG,
            {
                "hotkeys": {
                    "click_through": "ctrl+alt+k",
                    "toggle_visible": "   ",
                    "not_a_hotkey": "ctrl+alt+z",
                }
            },
        )
        self.assertEqual(cfg["hotkeys"]["click_through"], "ctrl+alt+k")
        self.assertEqual(
            cfg["hotkeys"]["toggle_visible"],
            config.DEFAULT_CONFIG["hotkeys"]["toggle_visible"],
        )
        self.assertNotIn("not_a_hotkey", cfg["hotkeys"])

    def test_invalid_values_log_readable_warning(self):
        LOG_BUFFER.append("TEST", "marker-before-config-warning")
        config._merge(config.DEFAULT_CONFIG, {"lan_access": "false"})
        recent = LOG_BUFFER.recent(50)
        self.assertTrue(
            any(
                e.tag == "CONFIG" and "lan_access" in e.message and e.level == "WARN"
                for e in recent
            ),
            [e.format_line() for e in recent[-5:]],
        )

    def test_save_config_roundtrip_rejects_bad_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hud_config.json"
            with patch.object(config, "CONFIG_PATH", path):
                saved = config.save_config(
                    {"lan_access": "false", "opacity": 500, "display_mode": "dual"}
                )
                self.assertIs(saved["lan_access"], True)
                self.assertEqual(saved["opacity"], config.DEFAULT_CONFIG["opacity"])
                self.assertEqual(saved["display_mode"], "dual")
                on_disk = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(on_disk["display_mode"], "dual")


# ---------------------------------------------------------------------------
# 2. Server security: loopback-only, CSRF, pairing, validation
# ---------------------------------------------------------------------------


class ServerSecurityTests(unittest.TestCase):
    def setUp(self):
        self._orig_engine = server.engine
        self.engine = _StubEngine()
        server.engine = self.engine
        server.lan_pairing.set_required(False)
        server.lan_pairing.rotate_code()
        self.loopback = TestClient(server.app, client=LOOPBACK)
        self.lan = TestClient(server.app, client=LAN_CLIENT)

    def tearDown(self):
        server.engine = self._orig_engine
        server.lan_pairing.set_required(False)

    def test_high_risk_endpoints_reject_non_loopback(self):
        self.assertEqual(
            self.lan.post(
                "/api/capture/start",
                json={"monitor_index": 1, "interval_sec": 0.9},
            ).status_code,
            403,
        )
        self.assertEqual(self.lan.get("/api/hud/config").status_code, 403)
        self.assertEqual(self.lan.post("/api/hud/config", json={}).status_code, 403)
        self.assertEqual(self.lan.post("/api/hud/reset-position").status_code, 403)
        self.assertEqual(self.lan.post("/api/lan/pairing/reset").status_code, 403)
        self.assertEqual(self.lan.get("/api/lan/pairing").status_code, 403)

    def test_loopback_is_allowed(self):
        resp = self.loopback.get("/api/lan/pairing")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("code", resp.json())

    def test_csrf_cross_site_origin_rejected(self):
        resp = self.loopback.post(
            "/api/hud/probe",
            json={"hotkeys": {}},
            headers={"Origin": "http://evil.example"},
        )
        self.assertEqual(resp.status_code, 403)

    def test_csrf_sec_fetch_cross_site_rejected(self):
        resp = self.loopback.post(
            "/api/hud/probe",
            json={"hotkeys": {}},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(resp.status_code, 403)

    def test_csrf_same_origin_and_absent_origin_allowed(self):
        ok = self.loopback.post(
            "/api/hud/probe",
            json={"hotkeys": {}},
            headers={"Origin": "http://testserver"},
        )
        self.assertEqual(ok.status_code, 200)
        ok2 = self.loopback.post("/api/hud/probe", json={"hotkeys": {}})
        self.assertEqual(ok2.status_code, 200)

    def test_lan_pairing_flow(self):
        code = server.lan_pairing.rotate_code()
        wrong = "000000" if code != "000000" else "111111"
        server.lan_pairing.set_required(True)

        self.assertEqual(self.lan.get("/api/state").status_code, 401)
        self.assertEqual(self.loopback.get("/api/state").status_code, 200)

        bad = self.lan.post("/api/lan/pair", json={"code": wrong})
        self.assertEqual(bad.status_code, 401)
        self.assertIn("配对码", bad.json()["detail"])

        good = self.lan.post("/api/lan/pair", json={"code": code})
        self.assertEqual(good.status_code, 200)
        token = good.json()["token"]
        self.assertTrue(token)

        # Cookie persisted by TestClient -> subsequent requests pass.
        self.assertEqual(self.lan.get("/api/state").status_code, 200)

        # Header token works for a fresh (cookie-less) client too.
        fresh = TestClient(server.app, client=LAN_CLIENT)
        self.assertEqual(fresh.get("/api/state").status_code, 401)
        self.assertEqual(
            fresh.get("/api/state", headers={"X-Pairing-Token": token}).status_code,
            200,
        )

    def test_pairing_toggle_is_loopback_only(self):
        resp = self.lan.post("/api/lan/pairing", json={"required": True})
        self.assertEqual(resp.status_code, 403)

        resp = self.loopback.post("/api/lan/pairing", json={"required": True})
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()["required"])
        server.lan_pairing.set_required(False)

    def test_clue_invalid_inputs_return_400(self):
        self.assertEqual(
            self.loopback.post(
                "/api/clue", json={"kind": "category", "key": "abc"}
            ).status_code,
            400,
        )
        self.assertEqual(
            self.loopback.post(
                "/api/clue", json={"kind": "bogus", "key": "1"}
            ).status_code,
            400,
        )
        self.assertEqual(
            self.loopback.post(
                "/api/clue", json={"kind": "cell_size", "key": "99"}
            ).status_code,
            400,
        )
        self.assertEqual(
            self.loopback.post(
                "/api/clue", json={"kind": "quality", "key": "not-a-quality"}
            ).status_code,
            400,
        )
        self.assertEqual(
            self.loopback.post("/api/clue", json={"kind": "total_items"}).status_code,
            400,
        )

    def test_state_carries_state_version(self):
        resp = self.loopback.get("/api/state")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["state_version"], 7)
        self.engine._state_version = 8
        self.assertEqual(self.loopback.get("/api/state").json()["state_version"], 8)


# ---------------------------------------------------------------------------
# 3. Log redaction & rolling buffer
# ---------------------------------------------------------------------------


class IssueExportRedactionTests(unittest.TestCase):
    def test_windows_and_unix_home_redaction(self):
        text = (
            r"C:\Users\alice\AppData\zzz.log  "
            "/home/bob/tmp/a.txt  /Users/carol/b.png"
        )
        out = redact_text(text)
        self.assertNotIn("alice", out)
        self.assertNotIn("bob", out)
        self.assertNotIn("carol", out)
        self.assertIn(r"C:\Users\<REDACTED>", out)
        self.assertIn("/home/<REDACTED>", out)
        self.assertIn("/Users/<REDACTED>", out)

    def test_private_ip_redaction_keeps_public_ips(self):
        out = redact_text("10.2.3.4 172.20.5.6 172.32.0.1 192.168.31.7 8.8.8.8")
        self.assertNotIn("10.2.3.4", out)
        self.assertNotIn("172.20.5.6", out)
        self.assertNotIn("192.168.31.7", out)
        self.assertIn("172.32.0.1", out)  # outside RFC1918 range
        self.assertIn("8.8.8.8", out)

    def test_nickname_redaction_longest_first(self):
        out = redact_text("玩家甲 和 玩家甲乙 在场上", nicknames=["玩家甲", "玩家甲乙"])
        self.assertNotIn("玩家甲", out)
        self.assertNotIn("玩家甲乙", out)
        self.assertEqual(out.count("<PLAYER>"), 2)

    def test_bundle_logs_are_redacted(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            entries = [
                LogEntry(
                    ts=1_700_000_000.0,
                    level="ERROR",
                    tag="APP",
                    message=r"path=C:\Users\alice\secret.log ip=192.168.1.9 玩家甲",
                )
            ]
            info = export_issue_bundle(
                "10m",
                entries=entries,
                settlement_path=tmp_path / "missing.jsonl",
                output_dir=tmp_path,
                config_snapshot={"lan_access": False},
                now=1_700_000_100.0,
            )
            with zipfile.ZipFile(info["zip_path"]) as zf:
                logs = zf.read("logs.txt").decode("utf-8")
            summary = str(info["summary_md"])
            for blob in (logs, summary):
                self.assertNotIn("alice", blob)
                self.assertNotIn("192.168.1.9", blob)
                self.assertIn("<REDACTED>", blob)


class RollingLogBufferTests(unittest.TestCase):
    def test_seq_is_monotonic(self):
        buf = RollingLogBuffer()
        s1 = buf.append("APP", "one").seq
        s2 = buf.append("APP", "two").seq
        self.assertGreater(s2, s1)
        self.assertEqual(buf.last_seq(), s2)
        self.assertEqual([e.seq for e in buf.recent(2)], [s1, s2])

    def test_file_handle_reused_for_appends(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = RollingLogBuffer()
            buf.set_file_logging(True, Path(tmp))
            try:
                path = buf.log_path
                self.assertIsNotNone(path)
                handle = buf._file_handle
                buf.append("APP", "line-1")
                buf.append("APP", "line-2")
                self.assertIs(buf._file_handle, handle)
                self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 2)
                buf.append("APP", "line-3")
                self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 3)
            finally:
                buf.close()
            self.assertIsNone(buf._file_handle)


# ---------------------------------------------------------------------------
# 4. Offline QR matrix generator
# ---------------------------------------------------------------------------


class OfflineQrTests(unittest.TestCase):
    def test_generates_square_matrix_of_supported_version(self):
        matrix = config.build_qr_matrix("http://192.168.1.5:8000/?pair=123456")
        size = len(matrix)
        self.assertIn(size, (25, 29, 33))  # Version 2 / 3 / 4
        self.assertTrue(all(len(row) == size for row in matrix))

    def test_finder_patterns_present(self):
        m = config.build_qr_matrix("hello")
        for r0, c0 in ((0, 0), (0, len(m) - 7), (len(m) - 7, 0)):
            self.assertTrue(m[r0][c0])
            self.assertTrue(m[r0][c0 + 6])
            self.assertTrue(m[r0 + 6][c0 + 6])
            self.assertFalse(m[r0 + 1][c0 + 1])
            self.assertTrue(m[r0 + 3][c0 + 3])

    def test_deterministic_and_version_grows_with_payload(self):
        short = config.build_qr_matrix("a")
        short2 = config.build_qr_matrix("a")
        self.assertEqual(short, short2)
        longer = config.build_qr_matrix("x" * 60)
        self.assertGreater(len(longer), len(short))

    def test_rejects_oversized_payload(self):
        with self.assertRaises(ValueError):
            config.build_qr_matrix("x" * 200)


if __name__ == "__main__":
    unittest.main()
