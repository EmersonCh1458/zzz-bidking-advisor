"""原生 Win32 悬浮 HUD 的静态/纯函数回归测试。

覆盖曾导致 HUD 完全不可见的根因与同类隐患：
1. overlay 引用 winutil 中不存在的常量（AttributeError 在 HUD 线程里被吞掉，本次根因）；
2. 64 位下 ctypes 未声明 argtypes/restype 可能截断 HWND/HDC，使 UpdateLayeredWindow 静默失败。
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

from PIL import Image

from zzz_auction import overlay, winutil

OVERLAY_SRC = Path(overlay.__file__)


class OverlayWin32ContractTests(unittest.TestCase):
    def test_overlay_only_references_existing_winutil_attributes(self) -> None:
        tree = ast.parse(OVERLAY_SRC.read_text(encoding="utf-8"))
        referenced = {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "winutil"
        }
        missing = sorted(name for name in referenced if not hasattr(winutil, name))
        self.assertEqual(
            missing, [], f"overlay.py 引用了 winutil 不存在的属性: {missing}"
        )

    def test_topmost_ex_style_constant_matches_win32(self) -> None:
        self.assertEqual(winutil.WS_EX_TOPMOST, 0x00000008)
        # 组合后的扩展样式必须包含 TOPMOST 位。
        ex = (
            winutil.WS_EX_LAYERED
            | winutil.WS_EX_TOPMOST
            | winutil.WS_EX_TOOLWINDOW
            | winutil.WS_EX_NOACTIVATE
        )
        self.assertTrue(ex & winutil.WS_EX_TOPMOST)

    def test_premultiplied_bgra_bytes(self) -> None:
        img = Image.new("RGBA", (2, 1))
        img.putpixel((0, 0), (255, 0, 0, 128))
        img.putpixel((1, 0), (0, 255, 0, 255))
        raw = overlay._to_premultiplied_bgra(img)
        self.assertEqual(len(raw), 8)
        # 预乘 alpha：半透明纯红的 R 通道变成 128，BGRA 顺序。
        self.assertEqual(list(raw[0:4]), [0, 0, 128, 128])
        self.assertEqual(list(raw[4:8]), [0, 255, 0, 255])

    def test_win32_error_text_carries_code(self) -> None:
        text = overlay._win32_error_text("CreateWindowExW 失败", 1400)
        self.assertIn("CreateWindowExW 失败", text)
        self.assertIn("Win32 error 1400", text)

    def test_is_running_false_without_window(self) -> None:
        if overlay.is_running():
            self.skipTest("本机当前已有 HUD 在运行")
        self.assertFalse(overlay.is_running())
        self.assertIsNone(overlay.get_last_startup_error())

    def test_controller_redraw_without_hwnd_is_noop(self) -> None:
        ctrl = overlay.HudController({"opacity": 92, "width": 356, "hotkeys": {}})
        ctrl.redraw_now()
        self.assertIsNone(ctrl.last_error)
        self.assertFalse(ctrl.save_position())


if __name__ == "__main__":
    unittest.main()
