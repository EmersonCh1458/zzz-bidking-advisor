from __future__ import annotations

import argparse
import socket
import threading
import time
import webbrowser
from typing import List, Optional, Sequence


def _local_connect_host(bind_host: str) -> str:
    cleaned = str(bind_host or "").strip()
    if cleaned in {"", "0.0.0.0", "::", "[::]"}:
        return "127.0.0.1"
    return cleaned


def _lan_ipv4_addresses() -> List[str]:
    candidates: List[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip:
                candidates.append(ip)
    except OSError:
        pass

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip:
                candidates.append(ip)
    except OSError:
        pass

    result: List[str] = []
    seen = set()
    for ip in candidates:
        if (
            not ip
            or ip == "0.0.0.0"
            or ip.startswith("127.")
            or ip.startswith("169.254.")
            or ip.startswith("198.18.")
            or ip.startswith("198.19.")
        ):
            continue
        if ip not in seen:
            seen.add(ip)
            result.append(ip)
    return result


def _format_access_lines(
    bind_host: str,
    port: int,
    lan_ips: Optional[Sequence[str]] = None,
) -> List[str]:
    local_host = _local_connect_host(bind_host)
    lines = [f"本机访问: http://{local_host}:{port}"]
    cleaned = str(bind_host or "").strip()
    if cleaned in {"", "0.0.0.0", "::", "[::]"}:
        ips = _lan_ipv4_addresses() if lan_ips is None else list(lan_ips)
        for ip in ips:
            lines.append(
                f"局域网访问: http://{ip}:{port}  (精简 HUD: http://{ip}:{port}/hud)"
            )
        lines.append(
            "提示: 同局域网手机/平板/电脑可直接打开上述地址；若连不上请在 Windows 防火墙放行该端口。"
        )
    return lines


def _wait_port(host: str, port: int, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.4):
                return True
        except OSError:
            time.sleep(0.15)
    return False


def _run_server(host: str, port: int) -> None:
    import os
    import sys
    import uvicorn

    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    from .server import app

    uvicorn.run(app, host=host, port=port, log_level="warning", log_config=None)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ZZZ Bidking Advisor 实时决策助手")
    parser.add_argument(
        "--host",
        default=None,
        help="监听地址（不指定时按 hud_config.json 的 lan_access 决定：默认 0.0.0.0）",
    )
    parser.add_argument("--port", type=int, default=8765, help="端口 (默认 8765)")
    parser.add_argument(
        "--lan",
        action="store_true",
        help="监听 0.0.0.0，允许同局域网设备访问",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="仅监听本机 127.0.0.1（关闭局域网访问）",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="启动时不自动打开浏览器（现已为默认行为）",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="启动时自动在本机打开浏览器控制台",
    )
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="悬浮 HUD 模式（置顶/半透明/鼠标穿透）",
    )
    parser.add_argument(
        "--hud-only",
        action="store_true",
        help="仅启动悬浮 HUD 窗口（连接到已运行的后端端口）",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="强制使用命令行模式启动（不弹出桌面控制盒 GUI）",
    )
    parser.add_argument(
        "--console",
        action="store_true",
        help="悬浮模式下同时在本机浏览器打开完整网页控制台",
    )
    parser.add_argument(
        "--overlay-size", default="380x330", help="悬浮窗尺寸，如 380x302"
    )
    parser.add_argument(
        "--overlay-opacity", type=int, default=92, help="悬浮窗初始不透明度 15~100"
    )
    parser.add_argument(
        "--overlay-pos", default="", help="悬浮窗左上角坐标，如 2100,120"
    )
    return parser


def _resolve_launch_options(args: argparse.Namespace, cfg: dict) -> tuple[str, bool]:
    if getattr(args, "host", None):
        bind_host = str(args.host).strip()
    elif getattr(args, "local_only", False):
        bind_host = "127.0.0.1"
    elif getattr(args, "lan", False):
        bind_host = "0.0.0.0"
    else:
        bind_host = "0.0.0.0" if cfg.get("lan_access", True) else "127.0.0.1"

    if getattr(args, "no_browser", False):
        should_open_browser = False
    elif getattr(args, "open_browser", False) or getattr(args, "console", False):
        should_open_browser = True
    else:
        should_open_browser = bool(cfg.get("auto_open_browser", False))

    return bind_host, should_open_browser


def main() -> None:
    from .config import load_config

    parser = _build_parser()
    args = parser.parse_args()
    cfg = load_config()
    bind_host, should_open_browser = _resolve_launch_options(args, cfg)

    local_host = _local_connect_host(bind_host)
    local_url = f"http://{local_host}:{args.port}"

    # ---------- 仅悬浮 HUD 子进程模式 ----------
    if args.hud_only:
        from .overlay import run_overlay

        run_overlay(local_url, cfg)
        return

    # ---------- 默认无 CLI 参数时优先启动轻量桌面控制盒 GUI ----------
    if (
        not args.cli
        and not args.overlay
        and not args.open_browser
        and not args.no_browser
        and not args.local_only
        and not args.lan
        and args.host is None
    ):
        try:
            from .gui_launcher import run_gui

            run_gui(port=args.port)
            return
        except ImportError:
            pass

    # ---------- 悬浮 HUD 模式：服务跑在后台线程，主线程留给 WebView ----------
    if args.overlay:
        from .overlay import run_overlay

        try:
            cfg["width"], cfg["height"] = (
                int(v) for v in args.overlay_size.lower().split("x")
            )
        except Exception:
            pass
        if args.overlay_opacity:
            cfg["opacity"] = args.overlay_opacity
        if args.overlay_pos:
            try:
                cfg["pos"] = [int(v) for v in args.overlay_pos.split(",")]
            except Exception:
                pass

        threading.Thread(
            target=_run_server, args=(bind_host, args.port), daemon=True
        ).start()
        if not _wait_port(local_host, args.port):
            print("后端启动超时，请检查端口是否被占用。")
            return

        if should_open_browser:
            threading.Thread(
                target=lambda: (time.sleep(0.8), webbrowser.open(local_url)),
                daemon=True,
            ).start()

        hk = cfg.get("hotkeys", {})
        print("悬浮 HUD 已启动")
        for line in _format_access_lines(bind_host, args.port):
            print(line)
        print(
            "热键: %s 穿透 | %s 显示/隐藏 | %s / %s 透明度"
            % (
                hk.get("click_through", "-"),
                hk.get("toggle_visible", "-"),
                hk.get("opacity_up", "-"),
                hk.get("opacity_down", "-"),
            )
        )
        print("热键想改：控制台「悬浮窗设置」里改，或直接编辑 hud_config.json")
        print("关闭悬浮窗即退出。")
        run_overlay(local_url, cfg)
        return

    # ---------- 普通模式：默认不自动弹浏览器，支持局域网访问 ----------
    if should_open_browser:

        def _open() -> None:
            time.sleep(1.2)
            webbrowser.open(local_url)

        threading.Thread(target=_open, daemon=True).start()

    print("ZZZ Bidking Advisor 已启动")
    for line in _format_access_lines(bind_host, args.port):
        print(line)
    _run_server(bind_host, args.port)


if __name__ == "__main__":
    main()
