"""Lightweight CustomTkinter desktop control box + pystray tray launcher."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import webbrowser
from tkinter import messagebox
from typing import Dict, List, Optional

import customtkinter as ctk
from PIL import Image, ImageDraw

from . import winutil
from .capture import list_monitors
from .cli import _format_access_lines, _local_connect_host, _run_server, _wait_port
from .config import load_config, save_config
from .issue_export import LOG_BUFFER, SliceMode, export_issue_bundle

GITHUB_ISSUE_URL = (
    "https://github.com/EmersonCh1458/zzz-bidking-advisor/issues/new"
    "?template=bug_report.yml"
)

SLICE_LABELS: Dict[str, SliceMode] = {
    "智能按报错位置切片（推荐）": "smart",
    "最近 10 分钟": "10m",
    "最近 20 分钟": "20m",
}


def _make_tray_icon() -> Image.Image:
    img = Image.new("RGBA", (64, 64), (20, 23, 28, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((4, 4, 59, 59), outline=(240, 180, 41, 255), width=3)
    draw.polygon([(32, 14), (48, 32), (32, 50), (16, 32)], fill=(240, 180, 41, 255))
    return img


class ControlBoxApp:
    """Main desktop launcher wrapping the FastAPI backend and optional HUD."""

    def __init__(self, port: int = 8765) -> None:
        self.port = int(port)
        self.cfg = load_config()
        self.monitors = list_monitors() or [{"index": 1, "label": "显示器 1 (默认)"}]
        self._hud_proc: Optional[subprocess.Popen] = None
        self._tray = None
        self._closing = False
        self._backend_ready = False
        self._last_rendered_count = 0

        LOG_BUFFER.set_file_logging(bool(self.cfg.get("log_to_file", False)))

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.root = ctk.CTk()
        self.root.title("ZZZ Bidking Advisor 控制台 · v0.5.0-alpha")
        self.root.geometry("690x760")
        self.root.minsize(640, 700)
        self.root.configure(fg_color="#14171c")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close_requested)

        self._build_ui()
        self._start_backend()
        self._start_tray()
        self.root.after(400, self._poll_logs)

    # ---------- UI 构建 ----------

    def _build_ui(self) -> None:
        wrap = ctk.CTkFrame(self.root, fg_color="transparent")
        wrap.pack(fill="both", expand=True, padx=14, pady=12)

        # 1. 运行控制与模式预设
        c1 = ctk.CTkFrame(
            wrap,
            fg_color="#1b2028",
            border_color="#2b323d",
            border_width=1,
            corner_radius=8,
        )
        c1.pack(fill="x", pady=(0, 10))

        h1 = ctk.CTkFrame(c1, fg_color="transparent")
        h1.pack(fill="x", padx=12, pady=(10, 6))
        ctk.CTkLabel(
            h1,
            text="运行控制与模式预设",
            font=("Microsoft YaHei UI", 12, "bold"),
            text_color="#9aa6b6",
        ).pack(side="left")
        self.status_lbl = ctk.CTkLabel(
            h1,
            text="● 服务启动中…",
            font=("Microsoft YaHei UI", 11, "bold"),
            text_color="#f0b429",
        )
        self.status_lbl.pack(side="right")

        r1 = ctk.CTkFrame(c1, fg_color="transparent")
        r1.pack(fill="x", padx=12, pady=4)

        self.mode_var = ctk.StringVar(
            value="双屏模式 (浏览器)"
            if self.cfg.get("display_mode") == "dual"
            else "单屏模式 (HUD)"
        )
        self.mode_seg = ctk.CTkSegmentedButton(
            r1,
            values=["单屏模式 (HUD)", "双屏模式 (浏览器)"],
            variable=self.mode_var,
            command=self._on_display_mode_changed,
            selected_color="#2b3340",
            selected_hover_color="#353f4e",
            unselected_color="#12151a",
            text_color="#e6ebf2",
            font=("Microsoft YaHei UI", 11),
        )
        self.mode_seg.pack(side="left", padx=(0, 8))

        mon_labels = [m["label"] for m in self.monitors]
        self.mon_var = ctk.StringVar(value=mon_labels[0])
        self.mon_menu = ctk.CTkOptionMenu(
            r1,
            values=mon_labels,
            variable=self.mon_var,
            fg_color="#12151a",
            button_color="#252c37",
            font=("Microsoft YaHei UI", 11),
            width=185,
        )
        self.mon_menu.pack(side="left", padx=(0, 8))

        self.capture_btn = ctk.CTkButton(
            r1,
            text="▶ 开始持续捕获",
            command=self._toggle_capture,
            fg_color="#2c7a52",
            hover_color="#359463",
            font=("Microsoft YaHei UI", 11, "bold"),
            width=120,
        )
        self.capture_btn.pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            r1,
            text="打开网页盘面",
            command=self._open_web_console,
            fg_color="#252c37",
            hover_color="#313a48",
            font=("Microsoft YaHei UI", 11),
            width=105,
        ).pack(side="left")

        grid = ctk.CTkFrame(c1, fg_color="transparent")
        grid.pack(fill="x", padx=12, pady=(6, 10))
        grid.columnconfigure((0, 1), weight=1)

        self.hud_var = ctk.BooleanVar(value=bool(self.cfg.get("hud_enabled", True)))
        self.auto_var = ctk.BooleanVar(value=bool(self.cfg.get("auto_capture", True)))
        self.log_var = ctk.BooleanVar(value=bool(self.cfg.get("log_to_file", False)))
        self.settle_var = ctk.BooleanVar(
            value=bool(self.cfg.get("save_settlements", False))
        )
        self.lan_var = ctk.BooleanVar(value=bool(self.cfg.get("lan_access", True)))

        ctk.CTkSwitch(
            grid,
            text="置顶悬浮 HUD（原生透明窗）",
            variable=self.hud_var,
            command=self._on_hud_toggled,
            font=("Microsoft YaHei UI", 11),
            progress_color="#2c7a52",
        ).grid(row=0, column=0, sticky="w", pady=4)
        ctk.CTkSwitch(
            grid,
            text="写入磁盘运行日志（Log 模式）",
            variable=self.log_var,
            command=self._on_log_toggled,
            font=("Microsoft YaHei UI", 11),
            progress_color="#2c7a52",
        ).grid(row=0, column=1, sticky="w", pady=4)
        ctk.CTkSwitch(
            grid,
            text="保存战报（settlements.jsonl）",
            variable=self.settle_var,
            command=self._on_settle_toggled,
            font=("Microsoft YaHei UI", 11),
            progress_color="#2c7a52",
        ).grid(row=1, column=0, sticky="w", pady=4)
        ctk.CTkSwitch(
            grid,
            text="允许局域网手机访问（重启生效）",
            variable=self.lan_var,
            command=self._on_lan_toggled,
            font=("Microsoft YaHei UI", 11),
            progress_color="#2c7a52",
        ).grid(row=1, column=1, sticky="w", pady=4)
        ctk.CTkSwitch(
            grid,
            text="后端就绪后自动开始捕获（显示器选择同上）",
            variable=self.auto_var,
            command=self._on_auto_capture_toggled,
            font=("Microsoft YaHei UI", 11),
            progress_color="#2c7a52",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=4)

        # 2. 实时信息与日志面板
        c2 = ctk.CTkFrame(
            wrap,
            fg_color="#1b2028",
            border_color="#2b323d",
            border_width=1,
            corner_radius=8,
        )
        c2.pack(fill="both", expand=True, pady=(0, 10))

        h2 = ctk.CTkFrame(c2, fg_color="transparent")
        h2.pack(fill="x", padx=12, pady=(10, 6))
        ctk.CTkLabel(
            h2,
            text="实时运行信息与日志",
            font=("Microsoft YaHei UI", 12, "bold"),
            text_color="#9aa6b6",
        ).pack(side="left")
        ctk.CTkButton(
            h2,
            text="复制当前日志",
            command=self._copy_logs,
            fg_color="#252c37",
            hover_color="#313a48",
            width=92,
            height=24,
            font=("Microsoft YaHei UI", 10),
        ).pack(side="right")

        self.log_box = ctk.CTkTextbox(
            c2,
            fg_color="#0e1116",
            border_color="#242a33",
            border_width=1,
            text_color="#b7c2d0",
            font=("Consolas", 11),
            wrap="word",
        )
        self.log_box.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self.log_box.configure(state="disabled")

        # 3. 问题反馈 · 快速脱敏打包提 Issue
        c4 = ctk.CTkFrame(
            wrap,
            fg_color="#1b222c",
            border_color="#2e4a5e",
            border_width=1,
            corner_radius=8,
        )
        c4.pack(fill="x")

        h4 = ctk.CTkFrame(c4, fg_color="transparent")
        h4.pack(fill="x", padx=12, pady=(8, 4))
        ctk.CTkLabel(
            h4,
            text="问题反馈 · 快速脱敏打包提 Issue",
            font=("Microsoft YaHei UI", 12, "bold"),
            text_color="#d7e4f2",
        ).pack(side="left")
        ctk.CTkLabel(
            h4,
            text="自动剥离 winner_name 昵称",
            font=("Microsoft YaHei UI", 10),
            text_color="#7dd3fc",
        ).pack(side="right")

        r4 = ctk.CTkFrame(c4, fg_color="transparent")
        r4.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(
            r4, text="时间范围：", font=("Microsoft YaHei UI", 11), text_color="#9aa6b6"
        ).pack(side="left")
        self.slice_var = ctk.StringVar(value="智能按报错位置切片（推荐）")
        ctk.CTkOptionMenu(
            r4,
            values=list(SLICE_LABELS.keys()),
            variable=self.slice_var,
            fg_color="#12151a",
            button_color="#252c37",
            font=("Microsoft YaHei UI", 11),
            width=215,
        ).pack(side="left", padx=(4, 8))

        ctk.CTkButton(
            r4,
            text="打包脱敏报告并复制模板",
            command=self._export_issue,
            fg_color="#f0b429",
            hover_color="#d99a1f",
            text_color="#111418",
            font=("Microsoft YaHei UI", 11, "bold"),
            width=175,
        ).pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            r4,
            text="打开 GitHub Issue",
            command=lambda: webbrowser.open(GITHUB_ISSUE_URL),
            fg_color="#252c37",
            hover_color="#313a48",
            font=("Microsoft YaHei UI", 11),
            width=115,
        ).pack(side="left")

        self.issue_status_lbl = ctk.CTkLabel(
            c4,
            text="支持导出智能报错前后 5 分钟 / 最近 10 分钟 / 最近 20 分钟的日志与脱敏 settlements.jsonl。",
            font=("Microsoft YaHei UI", 10),
            text_color="#8c96a4",
            anchor="w",
            justify="left",
        )
        self.issue_status_lbl.pack(fill="x", padx=12, pady=(2, 8))

    # ---------- 后台与 HUD 调度 ----------

    def _bind_host(self) -> str:
        return "0.0.0.0" if self.lan_var.get() else "127.0.0.1"

    def _local_url(self) -> str:
        return f"http://{_local_connect_host(self._bind_host())}:{self.port}"

    def _start_backend(self) -> None:
        host = self._bind_host()
        self._server_error: Optional[str] = None

        def _serve() -> None:
            try:
                _run_server(host, self.port)
            except Exception as exc:
                self._server_error = str(exc)
                LOG_BUFFER.append("BOOT", f"后端启动失败: {exc}", level="ERROR")

        threading.Thread(target=_serve, daemon=True).start()

        def _wait_ready() -> None:
            local = _local_connect_host(host)
            ok = _wait_port(local, self.port, timeout=15.0)
            if not ok:
                if self._server_error is None:
                    LOG_BUFFER.append(
                        "BOOT",
                        f"后端启动超时（端口 {self.port} 可能被占用或服务未就绪）",
                        level="ERROR",
                    )
                return
            LOG_BUFFER.append("READY", f"后端已启动，监听 {host}:{self.port}")
            for line in _format_access_lines(host, self.port):
                LOG_BUFFER.append("URL", line)
            self.root.after(0, self._on_backend_ready)

        threading.Thread(target=_wait_ready, daemon=True).start()

    def _on_backend_ready(self) -> None:
        self._backend_ready = True
        self.status_lbl.configure(
            text=f"● 服务运行中 · {_local_connect_host(self._bind_host())}:{self.port}",
            text_color="#3ddc84",
        )
        if self.hud_var.get():
            self._start_hud()
        if self.cfg.get("display_mode") == "dual":
            webbrowser.open(self._local_url())
        if self.auto_var.get():
            # Let the first web/HUD state request settle before capturing.
            self.root.after(600, self._auto_start_capture)

    def _start_hud(self) -> None:
        from . import overlay
        from .server import get_state

        if overlay.is_running():
            return
        try:
            overlay.start_overlay_thread(
                self._local_url(), self.cfg, state_provider=get_state
            )
        except Exception as exc:
            LOG_BUFFER.append("HUD", f"悬浮 HUD 启动失败: {exc}", level="ERROR")
            return

        LOG_BUFFER.append("HUD", "正在启动原生置顶悬浮 HUD…")

        def _wait_hud() -> None:
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                if overlay.is_running():
                    LOG_BUFFER.append("HUD", "原生置顶悬浮 HUD 已启动（零 WebView）")
                    return
                if (
                    overlay.get_active_controller() is None
                    and overlay.get_last_startup_error()
                ):
                    break
                time.sleep(0.1)
            err = overlay.get_last_startup_error() or "窗口未能创建（详见运行日志）"
            LOG_BUFFER.append("HUD", f"悬浮 HUD 启动失败: {err}", level="ERROR")

        threading.Thread(target=_wait_hud, name="zzz-hud-watch", daemon=True).start()

    def _stop_hud(self) -> None:
        from . import overlay

        if overlay.is_running() or overlay.get_active_controller() is not None:
            overlay.stop_overlay()
            LOG_BUFFER.append("HUD", "悬浮 HUD 已关闭")

    # ---------- 交互回调 ----------

    def _save_flags(self) -> None:
        self.cfg["display_mode"] = "dual" if "双屏" in self.mode_var.get() else "single"
        self.cfg["hud_enabled"] = bool(self.hud_var.get())
        self.cfg["auto_capture"] = bool(self.auto_var.get())
        self.cfg["log_to_file"] = bool(self.log_var.get())
        self.cfg["save_settlements"] = bool(self.settle_var.get())
        self.cfg["lan_access"] = bool(self.lan_var.get())
        self.cfg = save_config(self.cfg)

    def _on_display_mode_changed(self, value: str) -> None:
        if "双屏" in value:
            self._save_flags()
            LOG_BUFFER.append("MODE", "已切换至双屏模式，打开系统浏览器控制台")
            self._open_web_console()
        else:
            self.hud_var.set(True)
            self._save_flags()
            self._start_hud()
            LOG_BUFFER.append("MODE", "已切换至单屏模式，启用置顶悬浮 HUD")

    def _on_hud_toggled(self) -> None:
        self._save_flags()
        if self.hud_var.get():
            self._start_hud()
        else:
            self._stop_hud()

    def _on_log_toggled(self) -> None:
        enabled = bool(self.log_var.get())
        LOG_BUFFER.set_file_logging(enabled)
        self._save_flags()
        LOG_BUFFER.append("LOG", f"磁盘运行日志写入已{'开启' if enabled else '关闭'}")

    def _on_settle_toggled(self) -> None:
        self._save_flags()
        LOG_BUFFER.append(
            "SETTLE",
            f"本地战报保存 (settlements.jsonl) 已{'开启' if self.settle_var.get() else '关闭'}",
        )

    def _on_lan_toggled(self) -> None:
        self._save_flags()
        LOG_BUFFER.append(
            "NET",
            f"局域网访问已{'开启' if self.lan_var.get() else '关闭'}（重启应用生效）",
        )

    def _selected_monitor_index(self) -> int:
        label = self.mon_var.get()
        for m in self.monitors:
            if m["label"] == label:
                return int(m["index"])
        return 1

    def _on_auto_capture_toggled(self) -> None:
        self._save_flags()
        enabled = bool(self.auto_var.get())
        LOG_BUFFER.append("CAPTURE", f"启动后自动捕获已{'开启' if enabled else '关闭'}")
        if enabled and self._backend_ready:
            self._auto_start_capture()

    def _auto_start_capture(self) -> None:
        if self._closing or not self.auto_var.get():
            return
        self._start_capture(reason="启动后自动")

    def _start_capture(self, reason: str = "手动") -> None:
        from .server import engine

        if engine.worker.running:
            return
        idx = self._selected_monitor_index()
        try:
            engine.worker.start(monitor_index=idx, interval_sec=1.0)
        except Exception as exc:
            LOG_BUFFER.append(
                "CAPTURE",
                f"启动持续捕获失败: {type(exc).__name__}: {exc}",
                level="ERROR",
            )
            return
        running = engine.worker.running
        self.capture_btn.configure(
            text="■ 停止捕获" if running else "▶ 开始持续捕获",
            fg_color="#993b3b" if running else "#2c7a52",
            hover_color="#b54747" if running else "#359463",
        )
        LOG_BUFFER.append(
            "CAPTURE",
            f"开始持续捕获：显示器 {idx}（{reason}）"
            + (
                ""
                if running
                else f" · 线程未存活{(' · ' + engine.worker.last_error) if engine.worker.last_error else ''}"
            ),
            level="INFO" if running else "ERROR",
        )

    def _stop_capture(self) -> None:
        from .server import engine

        was_running = engine.worker.running
        engine.worker.stop()
        self.capture_btn.configure(
            text="▶ 开始持续捕获", fg_color="#2c7a52", hover_color="#359463"
        )
        LOG_BUFFER.append(
            "CAPTURE", "已停止屏幕捕获" if was_running else "屏幕捕获未在运行"
        )

    def _toggle_capture(self) -> None:
        from .server import engine

        if engine.worker.running:
            self._stop_capture()
        else:
            self._start_capture(reason="手动")

    def _open_web_console(self) -> None:
        webbrowser.open(self._local_url())

    def _copy_logs(self) -> None:
        text = "\n".join(e.format_line() for e in LOG_BUFFER.recent(100))
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.issue_status_lbl.configure(
            text="已复制当前运行日志到剪贴板。", text_color="#3ddc84"
        )

    def _export_issue(self) -> None:
        mode = SLICE_LABELS.get(self.slice_var.get(), "smart")
        res = export_issue_bundle(
            mode,
            config_snapshot=self.cfg,
            monitors=self.monitors,
        )
        zip_path = res["zip_path"]
        self.root.clipboard_clear()
        self.root.clipboard_append(res["summary_md"])
        self.issue_status_lbl.configure(
            text=f"已生成 {zip_path.name}（日志 {res['log_count']} 行 / 战报 {res['settlement_count']} 局），模板已复制。",
            text_color="#3ddc84",
        )
        try:
            os.startfile(str(zip_path.parent))
        except Exception:
            pass

    def _poll_logs(self) -> None:
        if self._closing:
            return
        from .server import engine

        if engine.worker.running:
            self.capture_btn.configure(
                text="■ 停止捕获", fg_color="#993b3b", hover_color="#b54747"
            )
        else:
            self.capture_btn.configure(
                text="▶ 开始持续捕获", fg_color="#2c7a52", hover_color="#359463"
            )

        entries = LOG_BUFFER.recent(80)
        if len(entries) != self._last_rendered_count or entries:
            rendered = "\n".join(e.format_line() for e in entries)
            self.log_box.configure(state="normal")
            self.log_box.delete("1.0", "end")
            self.log_box.insert("1.0", rendered)
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
            self._last_rendered_count = len(entries)
        self.root.after(600, self._poll_logs)

    # ---------- 托盘与退出 ----------

    def _start_tray(self) -> None:
        try:
            import pystray

            menu = pystray.Menu(
                pystray.MenuItem(
                    "打开控制盒",
                    lambda _i, _m: self.root.after(0, self._restore_window),
                    default=True,
                ),
                pystray.MenuItem(
                    "显隐/开关悬浮 HUD",
                    lambda _i, _m: self.root.after(0, self._tray_toggle_hud),
                ),
                pystray.MenuItem(
                    "复制脱敏 Issue 报告",
                    lambda _i, _m: self.root.after(0, self._export_issue),
                ),
                pystray.MenuItem(
                    "退出程序", lambda _i, _m: self.root.after(0, self._quit_app)
                ),
            )
            self._tray = pystray.Icon(
                "zzz-bidking-advisor", _make_tray_icon(), "ZZZ Bidking Advisor", menu
            )
            threading.Thread(target=self._tray.run, daemon=True).start()
        except Exception:
            self._tray = None

    def _tray_toggle_hud(self) -> None:
        self.hud_var.set(not self.hud_var.get())
        self._on_hud_toggled()

    def _restore_window(self) -> None:
        self.root.deiconify()
        self.root.lift()

    def _on_close_requested(self) -> None:
        if self._tray is not None:
            # Yes = minimize to tray, No = quit completely, Cancel = do nothing
            ans = messagebox.askyesnocancel(
                "关闭控制盒",
                "是否最小化到系统托盘继续运行？\n\n选择「是」最小化到托盘；\n选择「否」停止服务与悬浮窗并退出。",
                parent=self.root,
            )
            if ans is None:
                return
            if ans is True:
                self.root.withdraw()
                return
        self._quit_app()

    def _quit_app(self) -> None:
        self._closing = True
        try:
            from .server import engine

            engine.worker.stop()
        except Exception:
            pass
        self._stop_hud()
        if self._tray is not None:
            try:
                self._tray.stop()
            except Exception:
                pass
        try:
            self.root.destroy()
        except Exception:
            pass

    def run(self) -> None:
        self.root.mainloop()


def run_gui(port: int = 8765) -> None:
    try:
        winutil.enable_dpi_awareness()
    except Exception:
        pass
    ControlBoxApp(port=port).run()
