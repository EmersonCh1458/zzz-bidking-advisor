import subprocess
import sys
import threading
import time
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import numpy as np

from zzz_auction import server
from zzz_auction.capture import ScreenCaptureWorker
from zzz_auction.issue_export import LOG_BUFFER


class CaptureTests(unittest.TestCase):
    def test_restart_waits_for_in_flight_frame(self):
        first_frame = threading.Event()
        release_frame = threading.Event()
        second_frame = threading.Event()
        owners = []
        screen = SimpleNamespace(
            monitors=[None, {}], grab=lambda _: np.zeros((1, 1, 4), np.uint8)
        )

        def receive(_):
            owners.append(threading.current_thread())
            if len(owners) == 1:
                first_frame.set()
                release_frame.wait(5)
            else:
                second_frame.set()

        worker = ScreenCaptureWorker(receive, interval_sec=60)
        with patch(
            "zzz_auction.capture.mss.mss", side_effect=lambda: nullcontext(screen)
        ):
            worker.start()
            try:
                self.assertTrue(first_frame.wait(3))
                worker.stop()
                self.assertFalse(worker.running)
                restarting = threading.Thread(target=worker.start)
                restarting.start()
                try:
                    self.assertFalse(second_frame.wait(0.1))
                finally:
                    release_frame.set()
                    restarting.join(3)
                self.assertTrue(second_frame.wait(3))
                self.assertFalse(owners[0].is_alive())
                self.assertIsNot(owners[0], owners[1])
            finally:
                release_frame.set()
                worker.stop()
                worker._thread.join(3)
            self.assertFalse(worker._thread.is_alive())

    def test_slow_consumer_keeps_only_the_newest_frame(self):
        first_started = threading.Event()
        release_first = threading.Event()
        screen = SimpleNamespace(
            monitors=[None, {}],
            grab=lambda _: np.zeros((2, 2, 4), np.uint8),
        )

        def slow_receive(_):
            if not first_started.is_set():
                first_started.set()
                release_first.wait(5)

        worker = ScreenCaptureWorker(slow_receive, interval_sec=0.3)
        with patch(
            "zzz_auction.capture.mss.mss", side_effect=lambda: nullcontext(screen)
        ):
            worker.start()
            try:
                self.assertTrue(first_started.wait(2))
                time.sleep(0.8)
                self.assertEqual(worker.processed_frames, 1)
                self.assertGreaterEqual(worker.dropped_frames, 1)
            finally:
                release_first.set()
                worker.stop()
                worker._thread.join(3)
                if worker._capture_thread is not None:
                    worker._capture_thread.join(3)

    def test_capture_once_returns_bgr_frame(self):
        screen = SimpleNamespace(
            monitors=[None, {}],
            grab=lambda _: np.full((2, 2, 4), 7, np.uint8),
        )
        worker = ScreenCaptureWorker(lambda _frame: None)
        with patch(
            "zzz_auction.capture.mss.mss", side_effect=lambda: nullcontext(screen)
        ):
            frame = worker.capture_once()
        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape, (2, 2, 3))
        self.assertTrue(np.all(frame == 7))

    def test_process_error_survives_capture_success_and_is_logged(self):
        worker = ScreenCaptureWorker(lambda _frame: None)
        with patch("zzz_auction.capture.LOG_BUFFER.append") as append:
            worker._note_error("process", "视觉处理失败", RuntimeError("boom"))
            # A later successful grab must not mask the vision failure; only
            # the process loop may clear its own error domain.
            worker._clear_error("capture", "屏幕捕获")
        self.assertIn("boom", worker.last_error or "")
        append.assert_called_once()
        self.assertEqual(append.call_args.args[0], "CAPTURE")
        self.assertIn("视觉处理失败", append.call_args.args[1])
        self.assertEqual(append.call_args.kwargs.get("level"), "ERROR")


class CaptureImportWithoutMssTests(unittest.TestCase):
    def test_capture_and_server_import_without_mss(self):
        script = """
import builtins
real_import = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == 'mss' or name.startswith('mss.'):
        raise ImportError('mss intentionally blocked')
    return real_import(name, *args, **kwargs)
builtins.__import__ = blocked
from zzz_auction import capture, server  # noqa: F401
assert capture.mss is None
try:
    capture.list_monitors()
except RuntimeError as exc:
    assert 'mss' in str(exc)
else:
    raise AssertionError('expected RuntimeError when grabbing without mss')
print('ok')
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("ok", proc.stdout)


class CaptureEndpointLoggingTests(unittest.TestCase):
    def test_capture_endpoints_write_log_buffer(self):
        before = len(LOG_BUFFER.all_entries())
        with (
            patch.object(server.engine.worker, "start") as start,
            patch.object(
                type(server.engine.worker),
                "running",
                new_callable=PropertyMock,
                return_value=True,
            ),
        ):
            result = server.start_capture(
                server.StartCaptureReq(monitor_index=1, interval_sec=1.0)
            )
            self.assertTrue(result["running"])
            start.assert_called_once()

        with (
            patch.object(server.engine.worker, "stop") as stop,
            patch.object(
                type(server.engine.worker),
                "running",
                new_callable=PropertyMock,
                return_value=True,
            ),
        ):
            result = server.stop_capture()
            self.assertTrue(result["ok"])
            stop.assert_called_once()

        messages = [
            entry.message
            for entry in LOG_BUFFER.all_entries()[before:]
            if entry.tag == "CAPTURE"
        ]
        self.assertTrue(any("开始持续捕获" in message for message in messages))
        self.assertTrue(any("停止" in message for message in messages))
