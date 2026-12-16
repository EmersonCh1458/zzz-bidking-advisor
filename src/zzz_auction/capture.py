from __future__ import annotations

import threading
import time
from typing import Any, Callable, List, Optional

import cv2
import numpy as np

try:  # Keep module importable in headless environments without mss.
    import mss
except ImportError:  # pragma: no cover - depends on environment
    mss = None  # type: ignore[assignment]

from .issue_export import LOG_BUFFER


def _require_mss() -> Any:
    module = mss
    if module is None:
        try:
            import mss as module  # type: ignore[no-redef]
        except ImportError as exc:
            raise RuntimeError(
                "mss 未安装，无法执行屏幕捕获；请安装 mss 或仅使用无头测试"
            ) from exc
    return module


def list_monitors() -> List[dict]:
    """Return available monitors (1-based index matching mss.monitors[1:])."""
    with _require_mss().mss() as sct:
        mons = []
        for idx, m in enumerate(sct.monitors[1:], start=1):
            mons.append(
                {
                    "index": idx,
                    "left": m["left"],
                    "top": m["top"],
                    "width": m["width"],
                    "height": m["height"],
                    "label": f"显示器 {idx} ({m['width']}×{m['height']})",
                }
            )
        return mons


def _bgra_to_bgr(raw) -> np.ndarray:
    """Convert an mss BGRA grab to a contiguous 3-channel BGR frame."""
    frame = np.asarray(raw, dtype=np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)


class ScreenCaptureWorker:
    """Background screen capturer with a single-slot latest-frame queue.

    The capture thread only grabs frames.  A separate consumer thread runs the
    (potentially slow) vision pipeline on the newest frame and overwrites any
    frame that arrived while it was busy.  This keeps the pipeline from
    processing a backlog of stale frames during OCR-heavy phases.
    """

    def __init__(
        self,
        on_frame: Callable[[np.ndarray], None],
        monitor_index: int = 1,
        interval_sec: float = 0.85,
    ) -> None:
        self.on_frame = on_frame
        self.monitor_index = monitor_index
        self.interval_sec = interval_sec
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._capture_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._frame_ready = threading.Event()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_at: float = 0.0
        # Keep the two failure domains separate: a successful screen grab must
        # not erase a vision/on_frame error (and vice versa).
        self.capture_error: Optional[str] = None
        self.process_error: Optional[str] = None
        self._error_log_lock = threading.Lock()
        self._last_logged_errors: dict[str, str] = {}
        self._last_error_log_at: dict[str, float] = {}
        self.frame_count: int = 0
        self.processed_frames: int = 0
        self.dropped_frames: int = 0
        self.last_capture_ms: float = 0.0
        self.last_frame_age_ms: float = 0.0
        self.last_process_ms: float = 0.0

    @property
    def running(self) -> bool:
        return (
            self._thread is not None
            and self._thread.is_alive()
            and self._capture_thread is not None
            and self._capture_thread.is_alive()
            and not self._stop_event.is_set()
        )

    @property
    def last_error(self) -> Optional[str]:
        return self.process_error or self.capture_error

    def _note_error(self, kind: str, where: str, exc: BaseException) -> None:
        detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        if kind == "capture":
            self.capture_error = detail
        else:
            self.process_error = detail
        now = time.time()
        with self._error_log_lock:
            previous = self._last_logged_errors.get(kind)
            last_at = self._last_error_log_at.get(kind, 0.0)
            changed = detail != previous
            # A broken capture loop can fail several times per second.  Log the
            # first occurrence immediately, then only when the message changes
            # (at most once every 5s) or the same error persists for 30s.
            if changed and now - last_at < 5.0:
                return
            if not changed and now - last_at < 30.0:
                return
            self._last_logged_errors[kind] = detail
            self._last_error_log_at[kind] = now
        LOG_BUFFER.append("CAPTURE", f"{where}: {detail}", level="ERROR")

    def _clear_error(self, kind: str, where: str) -> None:
        previous = self.capture_error if kind == "capture" else self.process_error
        if previous is None:
            return
        if kind == "capture":
            self.capture_error = None
        else:
            self.process_error = None
        with self._error_log_lock:
            self._last_logged_errors.pop(kind, None)
            self._last_error_log_at[kind] = 0.0
        LOG_BUFFER.append("CAPTURE", f"{where}已恢复（此前: {previous}）")

    def start(
        self,
        monitor_index: Optional[int] = None,
        interval_sec: Optional[float] = None,
    ) -> None:
        with self._lock:
            if monitor_index is not None:
                self.monitor_index = monitor_index
            if interval_sec is not None:
                self.interval_sec = max(0.3, float(interval_sec))
            if self.running:
                return
            # Wait for an in-flight frame to finish before restarting.  The
            # public `_thread` remains the consumer thread so callers can join
            # the pipeline worker exactly as before.
            for thread in (self._thread, self._capture_thread):
                if thread is not None and thread.is_alive():
                    thread.join()
            self._stop_event = threading.Event()
            self._frame_ready.clear()
            with self._frame_lock:
                self._latest_frame = None
            self.capture_error = None
            self.process_error = None
            with self._error_log_lock:
                self._last_logged_errors.clear()
                self._last_error_log_at.clear()
            self._thread = threading.Thread(
                target=self._consume_loop,
                args=(self._stop_event,),
                name="zzz-capture-consumer",
                daemon=True,
            )
            self._capture_thread = threading.Thread(
                target=self._capture_loop,
                args=(self._stop_event,),
                name="zzz-capture-grabber",
                daemon=True,
            )
            self._capture_thread.start()
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            # Wake a consumer waiting on the single-slot event so it can exit.
            self._frame_ready.set()

    def capture_once(self) -> Optional[np.ndarray]:
        with _require_mss().mss() as sct:
            idx = self.monitor_index
            if idx < 1 or idx >= len(sct.monitors):
                idx = 1
            mon = sct.monitors[idx]
            raw = sct.grab(mon)
            return _bgra_to_bgr(raw)

    def _grab(self, sct: Any) -> np.ndarray:
        idx = self.monitor_index
        if idx < 1 or idx >= len(sct.monitors):
            idx = 1
        mon = sct.monitors[idx]
        raw = sct.grab(mon)
        return _bgra_to_bgr(raw)

    def _capture_loop(self, stop_event: threading.Event) -> None:
        try:
            with _require_mss().mss() as sct:
                while not stop_event.is_set():
                    t0 = time.perf_counter()
                    try:
                        frame = self._grab(sct)
                        captured_at = time.perf_counter()
                        with self._stats_lock:
                            self.frame_count += 1
                            self.last_capture_ms = round((captured_at - t0) * 1000.0, 1)
                        with self._frame_lock:
                            if self._latest_frame is not None:
                                self.dropped_frames += 1
                            self._latest_frame = frame
                            self._latest_at = captured_at
                            self._frame_ready.set()
                        self._clear_error("capture", "屏幕捕获")
                    except Exception as exc:
                        self._note_error("capture", "屏幕捕获失败", exc)
                    elapsed = time.perf_counter() - t0
                    # Keep capture gentle; the consumer is intentionally allowed
                    # to lag and always gets the newest frame.
                    sleep_s = max(0.2, self.interval_sec - elapsed)
                    stop_event.wait(sleep_s)
        except Exception as exc:
            self._note_error("capture", "屏幕捕获初始化/运行失败", exc)

    def _consume_loop(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            if not self._frame_ready.wait(0.2):
                continue
            with self._frame_lock:
                frame = self._latest_frame
                captured_at = self._latest_at
                self._latest_frame = None
                self._frame_ready.clear()
            if frame is None or stop_event.is_set():
                break
            with self._stats_lock:
                self.processed_frames += 1
                self.last_frame_age_ms = round(
                    (time.perf_counter() - captured_at) * 1000.0, 1
                )
            t0 = time.perf_counter()
            try:
                self.on_frame(frame)
                self._clear_error("process", "视觉处理")
            except Exception as exc:
                self._note_error("process", "视觉处理失败", exc)
            with self._stats_lock:
                self.last_process_ms = round((time.perf_counter() - t0) * 1000.0, 1)
