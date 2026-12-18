"""原生 Win32 分层窗口悬浮 HUD（无 WebView2 依赖）。

技术实现：
  1. WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
  2. Pillow RGBA 离屏绘制 3 行紧凑卡片 -> premultiplied BGRA -> UpdateLayeredWindow
  3. WS_EX_TRANSPARENT              -> 鼠标穿透（点击落到游戏里）
  4. SetWindowDisplayAffinity       -> 对截屏不可见（不污染盘面识别）
"""

from __future__ import annotations

import ctypes
import json
import os
import threading
import time
import urllib.request
from ctypes import wintypes
from typing import Any, Callable, Dict, Optional

import numpy as np
from PIL import Image

from . import winutil
from .config import HOTKEY_META, load_config, save_config
from .hud_renderer import BASE_HEIGHT, BASE_WIDTH, render_hud_image
from .throttle_log import log_throttled

HUD_TITLE = "ZZZ-BIDKING-ADVISOR-HUD"
OPACITY_STEPS = (100, 88, 76, 64, 52, 40)

WM_DESTROY = 0x0002
WM_CLOSE = 0x0010
WM_TIMER = 0x0113
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_APP_REDRAW = 0x8001

ULW_ALPHA = 0x00000002
AC_SRC_OVER = 0x00
AC_SRC_ALPHA = 0x01
DIB_RGB_COLORS = 0

_IS_WIN = winutil.IS_WINDOWS


def _log_overlay_failure(key: str, exc: BaseException, *, level: str = "WARN") -> None:
    """Log a hot-path HUD failure with per-key rate limiting."""
    log_throttled(
        "OVERLAY",
        f"overlay.{key}",
        f"{key} 失败: {type(exc).__name__}: {exc}",
        level=level,
    )


if _IS_WIN:
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _WNDPROC = ctypes.WINFUNCTYPE(
        ctypes.c_ssize_t,
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    )

    class _WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", _WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
            ("hIconSm", wintypes.HICON),
        ]

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class _BLENDFUNCTION(ctypes.Structure):
        _fields_ = [
            ("BlendOp", ctypes.c_byte),
            ("BlendFlags", ctypes.c_byte),
            ("SourceConstantAlpha", ctypes.c_byte),
            ("AlphaFormat", ctypes.c_byte),
        ]

    _user32.DefWindowProcW.argtypes = [
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    _user32.DefWindowProcW.restype = ctypes.c_ssize_t
    _user32.CreateWindowExW.argtypes = [
        wintypes.DWORD,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HWND,
        wintypes.HMENU,
        wintypes.HINSTANCE,
        wintypes.LPVOID,
    ]
    _user32.CreateWindowExW.restype = wintypes.HWND
    _gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC,
        ctypes.POINTER(_BITMAPINFOHEADER),
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        wintypes.HANDLE,
        wintypes.DWORD,
    ]
    _gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    _user32.UpdateLayeredWindow.argtypes = [
        wintypes.HWND,
        wintypes.HDC,
        ctypes.POINTER(wintypes.POINT),
        ctypes.POINTER(wintypes.SIZE),
        wintypes.HDC,
        ctypes.POINTER(wintypes.POINT),
        wintypes.COLORREF,
        ctypes.POINTER(_BLENDFUNCTION),
        wintypes.DWORD,
    ]
    _user32.UpdateLayeredWindow.restype = wintypes.BOOL

    # 64 位下不声明 restype/argtypes 会把 HWND/HDC/HBITMAP 截断成 c_int，
    # 表现为 CreateDIBSection / UpdateLayeredWindow 静默失败（HUD 透明不可见）。
    _kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _kernel32.GetModuleHandleW.restype = wintypes.HMODULE

    _user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
    _user32.RegisterClassExW.restype = ctypes.c_ushort
    _user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
    _user32.UnregisterClassW.restype = wintypes.BOOL

    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.ShowWindow.restype = wintypes.BOOL
    _user32.IsWindow.argtypes = [wintypes.HWND]
    _user32.IsWindow.restype = wintypes.BOOL
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.restype = wintypes.BOOL
    _user32.DestroyWindow.argtypes = [wintypes.HWND]
    _user32.DestroyWindow.restype = wintypes.BOOL
    _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetWindowRect.restype = wintypes.BOOL
    _user32.PostMessageW.argtypes = [
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    _user32.PostMessageW.restype = wintypes.BOOL
    _user32.GetMessageW.argtypes = [
        ctypes.POINTER(wintypes.MSG),
        wintypes.HWND,
        wintypes.UINT,
        wintypes.UINT,
    ]
    _user32.GetMessageW.restype = ctypes.c_int
    _user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.TranslateMessage.restype = wintypes.BOOL
    _user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.DispatchMessageW.restype = ctypes.c_ssize_t
    _user32.PostQuitMessage.argtypes = [ctypes.c_int]
    _user32.PostQuitMessage.restype = None
    _user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    _user32.GetCursorPos.restype = wintypes.BOOL
    _user32.SetCapture.argtypes = [wintypes.HWND]
    _user32.SetCapture.restype = wintypes.HWND
    _user32.ReleaseCapture.argtypes = []
    _user32.ReleaseCapture.restype = wintypes.BOOL
    _user32.LoadCursorW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
    _user32.LoadCursorW.restype = wintypes.HANDLE

    _user32.GetDC.argtypes = [wintypes.HWND]
    _user32.GetDC.restype = wintypes.HDC
    _user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    _user32.ReleaseDC.restype = ctypes.c_int

    _gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    _gdi32.CreateCompatibleDC.restype = wintypes.HDC
    _gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _gdi32.SelectObject.restype = wintypes.HGDIOBJ
    _gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _gdi32.DeleteObject.restype = wintypes.BOOL
    _gdi32.DeleteDC.argtypes = [wintypes.HDC]
    _gdi32.DeleteDC.restype = wintypes.BOOL
else:
    _user32 = None
    _gdi32 = None
    _kernel32 = None


def _to_premultiplied_bgra(img: Image.Image) -> bytes:
    """Convert RGBA PIL image to premultiplied BGRA bytes for UpdateLayeredWindow."""
    arr = np.array(img.convert("RGBA"), dtype=np.uint16)
    alpha = arr[..., 3:4]
    arr[..., :3] = (arr[..., :3] * alpha + 127) // 255
    bgra = arr[..., [2, 1, 0, 3]].astype(np.uint8)
    return bgra.tobytes()


_HGDI_ERROR = ctypes.c_void_p(-1).value


def _win32_error_text(prefix: str, code: Optional[int] = None) -> str:
    if code is None:
        code = ctypes.get_last_error()
    try:
        detail = ctypes.FormatError(code).strip()
    except Exception as exc:
        _log_overlay_failure("win32_error_text", exc, level="DEBUG")
        detail = ""
    return f"{prefix}: Win32 error {code}" + (f" ({detail})" if detail else "")


def _raise_win32(prefix: str) -> None:
    raise OSError(_win32_error_text(prefix))


def _push_layered_bitmap(hwnd: int, img: Image.Image, opacity_pct: int) -> None:
    """把 RGBA 图像推送到分层窗口。失败时抛 OSError，绝不静默变成全透明。"""
    if not _IS_WIN or not hwnd:
        return
    w, h = img.size
    raw = _to_premultiplied_bgra(img)

    screen_dc = _user32.GetDC(None)
    if not screen_dc:
        _raise_win32("GetDC")
    mem_dc = 0
    hbmp = 0
    old_bmp = 0
    try:
        mem_dc = _gdi32.CreateCompatibleDC(screen_dc)
        if not mem_dc:
            _raise_win32("CreateCompatibleDC")

        bmi = _BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.biWidth = w
        bmi.biHeight = -h  # top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0

        bits = ctypes.c_void_p()
        hbmp = _gdi32.CreateDIBSection(
            screen_dc, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(bits), None, 0
        )
        if not hbmp or not bits.value:
            _raise_win32("CreateDIBSection")

        old_bmp = _gdi32.SelectObject(mem_dc, hbmp)
        if not old_bmp or old_bmp == _HGDI_ERROR:
            old_bmp = 0
            _raise_win32("SelectObject")

        ctypes.memmove(bits.value, raw, len(raw))

        sz = wintypes.SIZE(w, h)
        pt_src = wintypes.POINT(0, 0)
        blend = _BLENDFUNCTION(
            AC_SRC_OVER,
            0,
            max(10, min(255, int(round(opacity_pct * 255 / 100)))),
            AC_SRC_ALPHA,
        )
        if not _user32.UpdateLayeredWindow(
            hwnd,
            screen_dc,
            None,
            ctypes.byref(sz),
            mem_dc,
            ctypes.byref(pt_src),
            0,
            ctypes.byref(blend),
            ULW_ALPHA,
        ):
            _raise_win32("UpdateLayeredWindow")
    finally:
        if mem_dc and old_bmp:
            _gdi32.SelectObject(mem_dc, old_bmp)
        if hbmp:
            _gdi32.DeleteObject(hbmp)
        if mem_dc:
            _gdi32.DeleteDC(mem_dc)
        _user32.ReleaseDC(None, screen_dc)


class HudController:
    """管理原生 Win32 悬浮 HUD 的位置、穿透、透明度、隐身与热键。"""

    def __init__(self, cfg: Optional[dict] = None) -> None:
        self.cfg = cfg or load_config()
        self.hwnd: Optional[int] = None
        self.opacity_index = self._nearest_step(int(self.cfg.get("opacity", 92)))
        self.click_through = True
        capture_visible = os.environ.get("ZZZ_HUD_CAPTURE_VISIBLE", "").strip().lower()
        self.capture_excluded = capture_visible not in ("1", "true", "yes", "on")
        self._visible = True
        self._hotkeys: Optional[winutil.HotkeyListener] = None
        self._pos = self.cfg.get("pos")
        self._width = int(self.cfg.get("width", BASE_WIDTH))
        self._dpi_scale = 1.0
        self._last_payload: Dict[str, Any] = {}
        self._last_signature: Optional[object] = None
        self._dirty = True
        self._state_lock = threading.Lock()
        self.last_error: Optional[str] = None

    @staticmethod
    def _nearest_step(pct: int) -> int:
        best = 0
        for i, v in enumerate(OPACITY_STEPS):
            if abs(v - pct) < abs(OPACITY_STEPS[best] - pct):
                best = i
        return best

    @property
    def opacity(self) -> int:
        return OPACITY_STEPS[self.opacity_index]

    @property
    def capture_visible(self) -> bool:
        return not self.capture_excluded

    def _apply_all(self) -> None:
        if not self.hwnd:
            return
        winutil.set_topmost(self.hwnd, True)
        winutil.set_tool_window(self.hwnd, True)
        winutil.set_click_through(self.hwnd, self.click_through)
        winutil.set_capture_excluded(self.hwnd, self.capture_excluded)

    def _request_redraw(self) -> None:
        with self._state_lock:
            self._dirty = True
        if _IS_WIN and self.hwnd:
            _user32.PostMessageW(self.hwnd, WM_APP_REDRAW, 0, 0)

    def attach_hwnd(self, hwnd: int) -> None:
        self.hwnd = hwnd
        if _IS_WIN and hasattr(_user32, "GetDpiForWindow"):
            try:
                dpi = int(_user32.GetDpiForWindow(hwnd))
                if dpi >= 96:
                    self._dpi_scale = dpi / 96.0
            except Exception as exc:
                _log_overlay_failure("attach_hwnd.dpi", exc)
                self._dpi_scale = 1.0
        self._place()
        self._apply_all()
        self._start_hotkeys()
        self.redraw_now(strict=True)

    def _place(self) -> None:
        if not self.hwnd:
            return
        if self._pos is not None:
            winutil.move_window(self.hwnd, int(self._pos[0]), int(self._pos[1]))
            return
        ax, ay, aw, ah = winutil.primary_work_area()
        x = ax + int(round(aw * 0.316))
        y = ay + int(round(ah * 0.014))
        winutil.move_window(self.hwnd, x, y)

    def _hotkey_bindings(self):
        actions = {
            "click_through": self.toggle_click_through,
            "toggle_visible": self.toggle_visible,
            "opacity_up": self.opacity_up,
            "opacity_down": self.opacity_down,
            "capture_toggle": self.toggle_capture,
        }
        bindings = []
        for name, cb in actions.items():
            spec = self.cfg.get("hotkeys", {}).get(name, "")
            parsed = winutil.parse_hotkey(spec)
            if parsed is None:
                continue
            mods, vk = parsed
            bindings.append((name, mods, vk, cb))
        return bindings

    def _start_hotkeys(self) -> None:
        self._hotkeys = winutil.HotkeyListener()
        self._hotkeys.start(self._hotkey_bindings())

    def hotkey_status(self) -> dict:
        status = self._hotkeys.status if self._hotkeys else {}
        return {name: bool(status.get(name, False)) for name in HOTKEY_META}

    def reload_hotkeys(self, new_cfg: dict) -> dict:
        self.cfg = new_cfg
        if self._hotkeys is None:
            return {}
        self._hotkeys.apply(self._hotkey_bindings())
        time.sleep(0.25)
        return self.hotkey_status()

    def shutdown(self) -> None:
        if self._hotkeys:
            self._hotkeys.stop()
            self._hotkeys = None

    def save_position(self) -> bool:
        if not self.hwnd:
            return False
        rect = winutil.get_window_rect(self.hwnd)
        if rect is None:
            return False
        self._pos = (int(rect[0]), int(rect[1]))
        try:
            fresh = load_config()
            fresh["pos"] = [self._pos[0], self._pos[1]]
            self.cfg = save_config(fresh)
        except Exception as exc:
            self.cfg["pos"] = [self._pos[0], self._pos[1]]
            _log_overlay_failure("save_position", exc)
        return True

    def reset_position(self) -> bool:
        self._pos = None
        try:
            fresh = load_config()
            fresh["pos"] = None
            self.cfg = save_config(fresh)
        except Exception as exc:
            self.cfg["pos"] = None
            _log_overlay_failure("reset_position", exc)
        self._place()
        return True

    def toggle_click_through(self) -> bool:
        self.click_through = not self.click_through
        if self.hwnd:
            winutil.set_click_through(self.hwnd, self.click_through)
        self._request_redraw()
        return self.click_through

    def toggle_capture(self) -> bool:
        self.capture_excluded = not self.capture_excluded
        if self.hwnd:
            ok = winutil.set_capture_excluded(self.hwnd, self.capture_excluded)
            if not ok:
                self.capture_excluded = not self.capture_excluded
        self._request_redraw()
        return not self.capture_excluded

    def cycle_opacity(self) -> int:
        self.opacity_index = (self.opacity_index + 1) % len(OPACITY_STEPS)
        self._request_redraw()
        return self.opacity

    def opacity_up(self) -> int:
        self.opacity_index = max(0, self.opacity_index - 1)
        self._request_redraw()
        return self.opacity

    def opacity_down(self) -> int:
        self.opacity_index = min(len(OPACITY_STEPS) - 1, self.opacity_index + 1)
        self._request_redraw()
        return self.opacity

    def hide_hud(self) -> None:
        self._set_visible(False)

    def toggle_visible(self) -> bool:
        self._set_visible(not self._visible)
        return self._visible

    def _set_visible(self, visible: bool) -> None:
        self._visible = visible
        if _IS_WIN and self.hwnd:
            _user32.ShowWindow(self.hwnd, 8 if visible else 0)  # SW_SHOWNA / SW_HIDE
            if visible:
                winutil.set_topmost(self.hwnd, True)
                winutil.set_capture_excluded(self.hwnd, self.capture_excluded)
                self._request_redraw()

    @staticmethod
    def _payload_signature(payload: Dict[str, Any]) -> object:
        """轻量签名：优先用后端单调递增的 state_version，避免重复渲染。"""
        version = payload.get("state_version")
        capture = payload.get("capture")
        cap_sig = (
            tuple(sorted(capture.items())) if isinstance(capture, dict) else capture
        )
        if isinstance(version, int):
            return ("v", version, cap_sig)
        return ("raw", repr(payload))

    def update_payload(self, payload: Dict[str, Any]) -> bool:
        """更新 HUD 数据；仅当内容真的变化时返回 True 并要求重绘。"""
        signature = self._payload_signature(payload)
        with self._state_lock:
            if signature == self._last_signature:
                return False
            self._last_signature = signature
            self._last_payload = payload
            self._dirty = True
        return True

    def redraw_now(self, strict: bool = False) -> None:
        """重绘 HUD。strict=True 时把 Win32/渲染错误抛给调用方（启动期）。"""
        if not _IS_WIN or not self.hwnd:
            return
        with self._state_lock:
            if not self._dirty and not strict:
                return
            payload = self._last_payload
            self._dirty = False
        try:
            img = render_hud_image(
                payload,
                scale=self._dpi_scale,
                capture_excluded=self.capture_excluded,
                click_through=self.click_through,
            )
            _push_layered_bitmap(self.hwnd, img, self.opacity)
            self.last_error = None
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            _log_overlay_failure("redraw", exc)
            if strict:
                raise


_active_controller: Optional[HudController] = None
_hud_thread: Optional[threading.Thread] = None
_last_startup_error: Optional[str] = None


def get_active_controller() -> Optional[HudController]:
    return _active_controller


def get_last_startup_error() -> Optional[str]:
    """最近一次 HUD 启动/运行期致命错误；成功启动后为 None。"""
    return _last_startup_error


def _report_error(message: str) -> None:
    global _last_startup_error
    _last_startup_error = message
    try:
        from .issue_export import LOG_BUFFER

        LOG_BUFFER.append("HUD", message, level="ERROR")
    except Exception as exc:
        _log_overlay_failure("report_error", exc)


def is_running() -> bool:
    """HUD 窗口是否真实存活（不依赖可能残留的 controller 引用）。"""
    ctrl = _active_controller
    if not _IS_WIN or ctrl is None or not ctrl.hwnd:
        return False
    if _hud_thread is not None and not _hud_thread.is_alive():
        return False
    try:
        return bool(_user32.IsWindow(ctrl.hwnd))
    except Exception as exc:
        _log_overlay_failure("is_running", exc)
        return False


def _fetch_http_state(url: str) -> Optional[Dict[str, Any]]:
    try:
        req = urllib.request.Request(url.rstrip("/") + "/api/state", method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        _log_overlay_failure("fetch_http_state", exc)
        return None


def run_overlay(
    url: str,
    cfg: Optional[dict] = None,
    state_provider: Optional[Callable[[], Dict[str, Any]]] = None,
) -> None:
    """阻塞运行原生 Win32 悬浮窗。"""
    global _active_controller, _last_startup_error
    if not _IS_WIN:
        raise RuntimeError("原生悬浮 HUD 仅支持 Windows")

    winutil.enable_dpi_awareness()
    cfg = cfg or load_config()
    controller = HudController(cfg)
    _active_controller = controller
    _last_startup_error = None

    stop_event = threading.Event()
    dragging = False
    drag_start_pt = wintypes.POINT()
    drag_start_rect = (0, 0)

    def _wnd_proc_inner(hwnd, msg, wparam, lparam):
        nonlocal dragging, drag_start_pt, drag_start_rect
        if msg == WM_LBUTTONDOWN and not controller.click_through:
            dragging = True
            _user32.GetCursorPos(ctypes.byref(drag_start_pt))
            rect = winutil.get_window_rect(hwnd) or (0, 0, 0, 0)
            drag_start_rect = (rect[0], rect[1])
            _user32.SetCapture(hwnd)
            return 0
        if msg == WM_MOUSEMOVE and dragging:
            pt = wintypes.POINT()
            _user32.GetCursorPos(ctypes.byref(pt))
            nx = drag_start_rect[0] + (pt.x - drag_start_pt.x)
            ny = drag_start_rect[1] + (pt.y - drag_start_pt.y)
            winutil.move_window(hwnd, nx, ny)
            return 0
        if msg == WM_LBUTTONUP and dragging:
            dragging = False
            _user32.ReleaseCapture()
            controller.save_position()
            return 0
        if msg in (WM_APP_REDRAW, WM_TIMER):
            controller.redraw_now()
            return 0
        if msg == WM_CLOSE:
            stop_event.set()
            _user32.DestroyWindow(hwnd)
            return 0
        if msg == WM_DESTROY:
            stop_event.set()
            _user32.PostQuitMessage(0)
            return 0
        return _user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _wnd_proc(hwnd, msg, wparam, lparam):
        # ctypes 回调里抛异常会被打印成 "Exception ignored" 后吞掉，
        # 这里显式记录，避免 HUD 出错时完全无迹可寻。
        try:
            return _wnd_proc_inner(hwnd, msg, wparam, lparam)
        except Exception as exc:
            _report_error(f"HUD 窗口过程异常: {type(exc).__name__}: {exc}")
            return _user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    wnd_proc_cb = _WNDPROC(_wnd_proc)
    hinst = _kernel32.GetModuleHandleW(None)
    if not hinst:
        _active_controller = None
        raise RuntimeError(_win32_error_text("GetModuleHandleW 失败"))
    cls_name = f"ZzzAuctionNativeHud_{os.getpid()}_{threading.get_ident()}"

    wc = _WNDCLASSEXW()
    wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
    wc.lpfnWndProc = wnd_proc_cb
    wc.hInstance = hinst
    wc.hCursor = _user32.LoadCursorW(None, 32512)  # IDC_ARROW
    wc.lpszClassName = cls_name

    hwnd = None
    try:
        if not _user32.RegisterClassExW(ctypes.byref(wc)):
            raise RuntimeError(_win32_error_text("RegisterClassExW 失败"))

        ex_style = (
            winutil.WS_EX_LAYERED
            | winutil.WS_EX_TOPMOST
            | winutil.WS_EX_TOOLWINDOW
            | winutil.WS_EX_NOACTIVATE
        )
        hwnd = _user32.CreateWindowExW(
            ex_style,
            cls_name,
            HUD_TITLE,
            0x80000000,  # WS_POPUP
            0,
            0,
            BASE_WIDTH,
            BASE_HEIGHT,
            None,
            None,
            hinst,
            None,
        )
        if not hwnd:
            raise RuntimeError(_win32_error_text("CreateWindowExW 失败"))

        controller.attach_hwnd(hwnd)
        _user32.ShowWindow(hwnd, 8)  # SW_SHOWNA

        def _poller() -> None:
            while not stop_event.is_set():
                data = None
                if state_provider is not None:
                    try:
                        data = state_provider()
                    except Exception as exc:
                        _log_overlay_failure("state_provider", exc)
                        data = None
                else:
                    data = _fetch_http_state(url)
                if isinstance(data, dict):
                    if controller.update_payload(data):
                        _user32.PostMessageW(hwnd, WM_APP_REDRAW, 0, 0)
                    st = data.get("state") or {}
                    is_final = (
                        st.get("phase") in ("最终拍卖", "出价阶段")
                        or int(st.get("round_num") or 0) >= 5
                    )
                    stop_event.wait(0.25 if is_final else 0.70)
                else:
                    stop_event.wait(0.70)

        threading.Thread(target=_poller, name="zzz-hud-poller", daemon=True).start()

        msg = wintypes.MSG()
        while True:
            ret = _user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if ret == -1:
                raise RuntimeError(_win32_error_text("GetMessageW 失败"))
            if ret == 0:
                break
            _user32.TranslateMessage(ctypes.byref(msg))
            _user32.DispatchMessageW(ctypes.byref(msg))
    except BaseException as exc:
        if _last_startup_error is None:
            _report_error(f"悬浮 HUD 启动失败: {type(exc).__name__}: {exc}")
        raise
    finally:
        stop_event.set()
        controller.shutdown()
        _active_controller = None
        if hwnd:
            try:
                if _user32.IsWindow(hwnd):
                    _user32.DestroyWindow(hwnd)
            except Exception as exc:
                _log_overlay_failure("cleanup_destroy_window", exc)
        try:
            _user32.UnregisterClassW(cls_name, hinst)
        except Exception as exc:
            _log_overlay_failure("cleanup_unregister_class", exc)


def start_overlay_thread(
    url: str,
    cfg: Optional[dict] = None,
    state_provider: Optional[Callable[[], Dict[str, Any]]] = None,
) -> Optional[threading.Thread]:
    """在独立守护线程中启动原生悬浮 HUD（零子进程）。"""
    global _hud_thread, _active_controller, _last_startup_error
    if is_running():
        return _hud_thread

    # 清掉上一次启动失败/异常退出留下的陈旧 controller，允许重新启动。
    if _active_controller is not None:
        stale = _active_controller
        _active_controller = None
        try:
            stale.shutdown()
        except Exception as exc:
            _log_overlay_failure("stale_shutdown", exc)
    _last_startup_error = None

    def _runner() -> None:
        global _hud_thread, _active_controller, _last_startup_error
        try:
            run_overlay(url, cfg, state_provider=state_provider)
        except BaseException as exc:
            if _last_startup_error is None:
                _report_error(f"悬浮 HUD 线程异常: {type(exc).__name__}: {exc}")
            _active_controller = None
        finally:
            if _hud_thread is threading.current_thread():
                _hud_thread = None

    t = threading.Thread(target=_runner, name="zzz-native-hud", daemon=True)
    _hud_thread = t
    t.start()
    return t


def stop_overlay() -> None:
    """关闭正在运行的原生悬浮 HUD 窗口。"""
    ctrl = _active_controller
    if ctrl is not None and ctrl.hwnd and _IS_WIN:
        _user32.PostMessageW(ctrl.hwnd, WM_CLOSE, 0, 0)
