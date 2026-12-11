"""Windows 原生窗口工具：置顶 / 透明度 / 鼠标穿透 / 截图排除 / 全局热键。

全部用 ctypes 调用 user32，不依赖 pywin32，避免额外安装负担。
仅在 Windows 上可用；其它平台所有函数都是安全的空操作。
"""

from __future__ import annotations

import ctypes
import sys
import threading
from ctypes import wintypes
from typing import Callable, List, Optional, Tuple

IS_WINDOWS = sys.platform == "win32"

# ---------------- 常量 ----------------
GWL_EXSTYLE = -20
GWL_STYLE = -16

WS_CAPTION = 0x00C00000
WS_THICKFRAME = 0x00040000
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_TOPMOST = 0x00000008
WS_EX_NOACTIVATE = 0x08000000
WS_EX_APPWINDOW = 0x00040000

LWA_ALPHA = 0x00000002

HWND_TOPMOST = -1
HWND_NOTOPMOST = -2
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_SHOWWINDOW = 0x0040

WDA_NONE = 0x00000000
WDA_MONITOR = 0x00000001
WDA_EXCLUDEFROMCAPTURE = 0x00000011

WM_HOTKEY = 0x0312
WM_NCLBUTTONDOWN = 0x00A1
HTCAPTION = 2

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

if IS_WINDOWS:
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    # 64 位下必须用 Ptr 版本，否则会截断句柄
    if hasattr(_user32, "SetWindowLongPtrW"):
        _SetWindowLongPtr = _user32.SetWindowLongPtrW
        _GetWindowLongPtr = _user32.GetWindowLongPtrW
    else:  # 32 位 Python
        _SetWindowLongPtr = _user32.SetWindowLongW
        _GetWindowLongPtr = _user32.GetWindowLongW

    _SetWindowLongPtr.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    _SetWindowLongPtr.restype = ctypes.c_ssize_t
    _GetWindowLongPtr.argtypes = [wintypes.HWND, ctypes.c_int]
    _GetWindowLongPtr.restype = ctypes.c_ssize_t
else:
    _user32 = None
    _kernel32 = None
    _SetWindowLongPtr = None
    _GetWindowLongPtr = None


def hwnd_from_window(window) -> Optional[int]:
    """从 pywebview 的 Window 对象里挖出真正的 HWND。

    pywebview 各版本/后端暴露方式不同（native / gui / Handle），
    这里逐个尝试，最后退化为按标题查找。
    """
    if window is None:
        return None
    for attr in ("native", "gui"):
        obj = getattr(window, attr, None)
        if obj is None:
            continue
        handle = getattr(obj, "Handle", None)
        if handle is None:
            continue
        for conv in ("ToInt64", "ToInt32"):
            fn = getattr(handle, conv, None)
            if fn is not None:
                try:
                    return int(fn())
                except Exception:
                    pass
        try:
            return int(handle)
        except Exception:
            pass
    title = getattr(window, "title", None)
    if title:
        return find_window_by_title(title)
    return None


def find_window_by_title(title: str) -> Optional[int]:
    if not IS_WINDOWS or not title:
        return None
    hwnd = _user32.FindWindowW(None, title)
    return int(hwnd) if hwnd else None


def get_ex_style(hwnd: int) -> int:
    if not IS_WINDOWS or not hwnd:
        return 0
    return int(_GetWindowLongPtr(hwnd, GWL_EXSTYLE))


def set_topmost(hwnd: int, on: bool = True) -> None:
    if not IS_WINDOWS or not hwnd:
        return
    _user32.SetWindowPos(
        hwnd,
        HWND_TOPMOST if on else HWND_NOTOPMOST,
        0, 0, 0, 0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
    )


def set_opacity(hwnd: int, percent: float) -> None:
    """整体窗口透明度（20~100），等效 akasha-navigator 的透明度调节。"""
    if not IS_WINDOWS or not hwnd:
        return
    pct = max(15.0, min(100.0, float(percent)))
    ex = get_ex_style(hwnd)
    if not ex & WS_EX_LAYERED:
        _SetWindowLongPtr(hwnd, GWL_EXSTYLE, ex | WS_EX_LAYERED)
    alpha = int(round(pct / 100.0 * 255))
    _user32.SetLayeredWindowAttributes(hwnd, 0, alpha, LWA_ALPHA)


def set_click_through(hwnd: int, on: bool) -> bool:
    """鼠标穿透：开启后点击直接落到下面的游戏窗口。"""
    if not IS_WINDOWS or not hwnd:
        return False
    ex = get_ex_style(hwnd)
    new_ex = (ex | WS_EX_LAYERED | WS_EX_TRANSPARENT) if on else (ex & ~WS_EX_TRANSPARENT)
    _SetWindowLongPtr(hwnd, GWL_EXSTYLE, new_ex)
    _user32.SetWindowPos(
        hwnd, 0, 0, 0, 0, 0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
    )
    return on


def is_click_through(hwnd: int) -> bool:
    return bool(get_ex_style(hwnd) & WS_EX_TRANSPARENT)


def set_tool_window(hwnd: int, on: bool = True) -> None:
    """从 Alt+Tab 列表里隐藏，像个真正的 HUD。"""
    if not IS_WINDOWS or not hwnd:
        return
    ex = get_ex_style(hwnd)
    new_ex = (ex | WS_EX_TOOLWINDOW) & ~WS_EX_APPWINDOW if on else (ex & ~WS_EX_TOOLWINDOW) | WS_EX_APPWINDOW
    _SetWindowLongPtr(hwnd, GWL_EXSTYLE, new_ex)


def strip_caption(hwnd: int) -> None:
    """去掉标题栏和可调边框（无边框窗口兜底）。"""
    if not IS_WINDOWS or not hwnd:
        return
    style = int(_GetWindowLongPtr(hwnd, GWL_STYLE))
    style &= ~(WS_CAPTION | WS_THICKFRAME)
    _SetWindowLongPtr(hwnd, GWL_STYLE, style)
    _user32.SetWindowPos(
        hwnd, 0, 0, 0, 0, 0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
    )


def set_capture_excluded(hwnd: int, excluded: bool = True) -> bool:
    """开关「对屏幕截图 API 不可见」—— 关键一步！

    默认排除（excluded=True）：否则 mss 截屏会把悬浮窗自己也截进去，
    盘面识别直接被自己的 HUD 污染。

    关掉排除（excluded=False）：窗口会重新出现在截图里，方便录屏/截图分享。

    Win10 2004+ 支持 WDA_EXCLUDEFROMCAPTURE；老系统退化为 WDA_MONITOR。
    返回是否设置成功（WDA_MONITOR 在部分系统上会表现为「黑块」而不是完全透明）。
    """
    if not IS_WINDOWS or not hwnd:
        return False
    if not excluded:
        try:
            return bool(_user32.SetWindowDisplayAffinity(hwnd, WDA_NONE))
        except Exception:
            return False
    try:
        if _user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
            return True
    except Exception:
        pass
    try:
        return bool(_user32.SetWindowDisplayAffinity(hwnd, WDA_MONITOR))
    except Exception:
        return False


def begin_drag(hwnd: int) -> None:
    """模拟按住标题栏拖动（HUD 无边框窗口拖拽用）。"""
    if not IS_WINDOWS or not hwnd:
        return
    _user32.ReleaseCapture()
    _user32.SendMessageW(hwnd, WM_NCLBUTTONDOWN, HTCAPTION, 0)


def move_window(hwnd: int, x: int, y: int) -> None:
    if not IS_WINDOWS or not hwnd:
        return
    _user32.SetWindowPos(hwnd, 0, int(x), int(y), 0, 0, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE)


def resize_window(hwnd: int, width: int, height: int) -> None:
    """按真实像素改窗口大小。

    pywebview 的 window.resize() 会按它自己那套 DPI 系数缩放，
    在 175% 缩放的屏幕上会算错（窗口只有应有的一半），所以这里直接用 Win32。
    """
    if not IS_WINDOWS or not hwnd:
        return
    _user32.SetWindowPos(
        hwnd, 0, 0, 0, max(120, int(width)), max(120, int(height)),
        SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
    )


def get_window_rect(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    if not IS_WINDOWS or not hwnd:
        return None
    rect = wintypes.RECT()
    if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    return rect.left, rect.top, rect.right, rect.bottom


def primary_work_area() -> Tuple[int, int, int, int]:
    """主显示器工作区（已扣掉任务栏），返回 (left, top, width, height)。"""
    if not IS_WINDOWS:
        return 0, 0, 1920, 1080
    rect = wintypes.RECT()
    if _user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
        return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top
    return 0, 0, _user32.GetSystemMetrics(0), _user32.GetSystemMetrics(1)


_MODIFIER_ALIASES = {
    "ctrl": MOD_CONTROL, "control": MOD_CONTROL,
    "alt": MOD_ALT,
    "shift": MOD_SHIFT,
    "win": MOD_WIN, "super": MOD_WIN, "meta": MOD_WIN,
}

_VK_NAMES = {
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "space": 0x20, "tab": 0x09, "enter": 0x0D, "return": 0x0D,
    "esc": 0x1B, "escape": 0x1B, "backspace": 0x08,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    "insert": 0x2D, "delete": 0x2E,
    "minus": 0xBD, "equal": 0xBB, "comma": 0xBC, "period": 0xBE,
}
for _i in range(1, 13):
    _VK_NAMES["f%d" % _i] = 0x6F + _i

_VK_DISPLAY = {
    0x26: "↑", 0x28: "↓", 0x25: "←", 0x27: "→",
    0x20: "Space", 0x09: "Tab", 0x0D: "Enter", 0x1B: "Esc",
    0x08: "Backspace", 0x24: "Home", 0x23: "End",
    0x21: "PgUp", 0x22: "PgDn", 0x2D: "Insert", 0x2E: "Delete",
    0xBD: "-", 0xBB: "=", 0xBC: ",", 0xBE: ".",
}


def parse_hotkey(spec: str) -> Optional[Tuple[int, int]]:
    """把 "ctrl+alt+o" / "Ctrl+Alt+Up" 解析成 (modifiers, vk)。解析失败返回 None。"""
    if not spec or not isinstance(spec, str):
        return None
    parts = [p.strip().lower() for p in spec.replace(" ", "").split("+") if p.strip()]
    if not parts:
        return None
    mods = 0
    vk: Optional[int] = None
    for p in parts:
        if p in _MODIFIER_ALIASES:
            mods |= _MODIFIER_ALIASES[p]
        elif p in _VK_NAMES:
            vk = _VK_NAMES[p]
        elif len(p) == 1 and (p.isalnum()):
            vk = ord(p.upper())
        else:
            return None
    if vk is None:
        return None
    return mods, vk


def format_hotkey(mods: int, vk: int) -> str:
    """(modifiers, vk) -> "Ctrl+Alt+O"，用于界面显示。"""
    parts = []
    if mods & MOD_CONTROL:
        parts.append("Ctrl")
    if mods & MOD_ALT:
        parts.append("Alt")
    if mods & MOD_SHIFT:
        parts.append("Shift")
    if mods & MOD_WIN:
        parts.append("Win")
    key = _VK_DISPLAY.get(vk)
    if key is None:
        if 0x70 <= vk <= 0x7B:
            key = "F%d" % (vk - 0x6F)
        elif 0x30 <= vk <= 0x39 or 0x41 <= vk <= 0x5A:
            key = chr(vk)
        else:
            key = "VK_%02X" % vk
    parts.append(key)
    return "+".join(parts)


def probe_hotkey(mods: int, vk: int) -> bool:
    """临时注册一下再注销，用来判断组合键是否已被其它程序占用。"""
    if not IS_WINDOWS:
        return True
    hid = 0x7FFF
    if not _user32.RegisterHotKey(None, hid, mods | MOD_NOREPEAT, vk):
        return False
    _user32.UnregisterHotKey(None, hid)
    return True


class HotkeyListener:
    """独立线程里跑 RegisterHotKey + GetMessage 循环。

    不需要管理员权限，也不需要键盘钩子，比 keyboard 库干净得多。
    支持运行中动态换绑（apply），换绑结果通过 status 暴露，方便界面提示「被占用」。
    """

    WM_APP_REBIND = 0x8001

    def __init__(self) -> None:
        self._bindings: List[Tuple[str, int, int, Callable[[], None]]] = []
        self._pending: Optional[List[Tuple[str, int, int, Callable[[], None]]]] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._thread_id: Optional[int] = None
        self._lock = threading.Lock()
        self._handlers: Dict[int, Callable[[], None]] = {}
        self._ids: Dict[str, int] = {}
        self.status: Dict[str, bool] = {}
        self._next_id = 1

    def apply(self, bindings: List[Tuple[str, int, int, Callable[[], None]]]) -> None:
        """替换全部绑定。bindings 为 (name, modifiers, vk, callback)。"""
        with self._lock:
            self._pending = list(bindings)
        if self._thread_id:
            _user32.PostThreadMessageW(self._thread_id, self.WM_APP_REBIND, 0, 0)

    def start(self, bindings: List[Tuple[str, int, int, Callable[[], None]]]) -> None:
        if not IS_WINDOWS or self._thread is not None:
            return
        with self._lock:
            self._pending = list(bindings)
        self._thread = threading.Thread(target=self._run, name="hotkeys", daemon=True)
        self._thread.start()

    def _unregister_all(self) -> None:
        for hid in self._ids.values():
            _user32.UnregisterHotKey(None, hid)
        self._ids.clear()
        self._handlers.clear()

    def _register_all(self) -> None:
        with self._lock:
            bindings, self._pending = self._pending, None
        if bindings is None:
            return
        self.status = {}
        for name, mods, vk, cb in bindings:
            hid = self._next_id
            self._next_id += 1
            ok = bool(_user32.RegisterHotKey(None, hid, mods | MOD_NOREPEAT, vk))
            self.status[name] = ok
            if ok:
                self._ids[name] = hid
                self._handlers[hid] = cb

    def _run(self) -> None:
        self._thread_id = _kernel32.GetCurrentThreadId()
        self._register_all()
        msg = wintypes.MSG()
        while not self._stop.is_set():
            got = _user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if got == 0 or got == -1:
                break
            if msg.message == WM_HOTKEY:
                cb = self._handlers.get(int(msg.wParam))
                if cb is not None:
                    try:
                        cb()
                    except Exception:
                        pass
            elif msg.message == self.WM_APP_REBIND:
                self._unregister_all()
                self._register_all()
        self._unregister_all()

    def stop(self) -> None:
        self._stop.set()
        if self._thread_id:
            _user32.PostThreadMessageW(self._thread_id, 0x0012, 0, 0)  # WM_QUIT


def enable_dpi_awareness() -> None:
    """Enable Per-Monitor V2 DPI awareness on Windows (safe no-op elsewhere)."""
    if not IS_WINDOWS:
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        if hasattr(_user32, "SetProcessDpiAwarenessContext"):
            if _user32.SetProcessDpiAwarenessContext(ctypes.c_ssize_t(-4)):
                return
    except Exception:
        pass
    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=False)
        if shcore.SetProcessDpiAwareness(2) == 0:
            return
    except Exception:
        pass
    try:
        _user32.SetProcessDPIAware()
    except Exception:
        pass
