"""端到端验证原生 Win32 悬浮 HUD：窗口样式、可见性、分层位图、截图与停止清理。

用法（Windows，真实桌面会话）：
    .venv\\Scripts\\python.exe research\\verify_hud_overlay.py

退出码 0 = PASS/SKIP，1 = FAIL。
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path

# 必须在导入 overlay 之前设置：允许普通桌面截图捕获 HUD。
os.environ["ZZZ_HUD_CAPTURE_VISIBLE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from PIL import ImageGrab  # noqa: E402

from zzz_auction import overlay, winutil  # noqa: E402
from zzz_auction.hud_renderer import render_hud_image  # noqa: E402

SAMPLE = {
    "state": {
        "phase": "线索购买",
        "round_num": 1,
        "venue": "富豪场",
        "confidence": 0.92,
    },
    "prediction": None,
    "capture": {"fps": 30},
    "advice": None,
    "meta": {"source": "verify_hud_overlay"},
}

GWL_EXSTYLE = -20
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79


def _check(ok: bool, label: str, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not ok:
        raise AssertionError(label + (f": {detail}" if detail else ""))


def _ex_style(hwnd: int) -> int:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    try:
        fn = user32.GetWindowLongPtrW
    except AttributeError:  # 32 位 Python
        fn = user32.GetWindowLongW
    fn.argtypes = [wintypes.HWND, ctypes.c_int]
    fn.restype = ctypes.c_ssize_t
    return int(fn(hwnd, GWL_EXSTYLE))


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not sys.platform.startswith("win"):
        print("[SKIP] 仅 Windows 支持原生 HUD")
        return 0

    winutil.enable_dpi_awareness()
    cfg = {"opacity": 100, "width": 356, "hotkeys": {}, "pos": None}
    thread = overlay.start_overlay_thread(
        "http://127.0.0.1:1", cfg, state_provider=lambda: SAMPLE
    )
    _check(thread is not None, "start_overlay_thread 返回线程对象")

    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline and not overlay.is_running():
        time.sleep(0.1)
    err = overlay.get_last_startup_error()
    _check(overlay.is_running(), "HUD 窗口已创建并进入运行态", err or "")

    ctrl = overlay.get_active_controller()
    _check(ctrl is not None and bool(ctrl.hwnd), "controller/hwnd 已就绪")
    hwnd = int(ctrl.hwnd)
    user32 = ctypes.WinDLL("user32", use_last_error=True)

    _check(bool(user32.IsWindowVisible(hwnd)), "IsWindowVisible == True")
    ex = _ex_style(hwnd)
    for name, bit in (
        ("WS_EX_LAYERED", winutil.WS_EX_LAYERED),
        ("WS_EX_TOPMOST", winutil.WS_EX_TOPMOST),
        ("WS_EX_TOOLWINDOW", winutil.WS_EX_TOOLWINDOW),
        ("WS_EX_NOACTIVATE", winutil.WS_EX_NOACTIVATE),
    ):
        _check(bool(ex & bit), f"扩展样式包含 {name}", f"exstyle=0x{ex:08X}")

    rect = winutil.get_window_rect(hwnd)
    _check(rect is not None, "GetWindowRect 成功")
    x, y, right, bottom = rect
    w, h = right - x, bottom - y
    _check((w, h) == (356, 102), "窗口尺寸为 356x102", f"{w}x{h}")

    vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
    vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
    vw = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
    vh = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
    _check(
        x >= vx and y >= vy and right <= vx + vw and bottom <= vy + vh,
        "窗口位于虚拟桌面范围内",
        f"rect=({x},{y},{right},{bottom}) virtual=({vx},{vy},{vw},{vh})",
    )

    # strict 重绘：UpdateLayeredWindow 任一失败都会抛错，而不是静默全透明。
    ctrl.redraw_now(strict=True)
    _check(ctrl.last_error is None, "strict 重绘成功且无残留错误")

    time.sleep(0.6)  # 等 DWM 合成
    rendered = render_hud_image(
        SAMPLE, scale=ctrl._dpi_scale, capture_excluded=False, click_through=True
    )
    alpha = rendered.getchannel("A")
    expected = rendered.convert("RGB")
    shot = ImageGrab.grab(bbox=(x, y, right, bottom), all_screens=True).convert("RGB")
    _check(
        shot.size == expected.size,
        "截图区域尺寸匹配",
        f"{shot.size} vs {expected.size}",
    )

    exp = np.asarray(expected, dtype=np.int16)
    got = np.asarray(shot, dtype=np.int16)
    opaque = np.asarray(alpha) >= 240
    _check(
        int(opaque.sum()) > 500, "渲染图存在足够的非透明像素", f"{int(opaque.sum())}"
    )
    diff = np.abs(exp - got).max(axis=2)
    ratio = float((diff[opaque] <= 20).mean())
    _check(ratio >= 0.90, "屏幕截图与渲染内容一致", f"match={ratio:.3f}")

    overlay.stop_overlay()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and overlay.is_running():
        time.sleep(0.1)
    _check(not overlay.is_running(), "stop_overlay 后窗口已销毁")
    _check(overlay.get_active_controller() is None, "controller 已清理")

    print("\nRESULT: PASS")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nRESULT: FAIL — {type(exc).__name__}: {exc}")
        raise SystemExit(1)
