"""悬浮窗配置：热键、透明度、尺寸、位置。

配置落在项目根目录的 `hud_config.json`，改完不用重启程序，
在网页控制台的「悬浮窗设置」里点保存即可热生效。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from .paths import runtime_root

CONFIG_PATH = runtime_root() / "hud_config.json"

# 热键键名 -> (界面显示名, 说明)
HOTKEY_META: Dict[str, Dict[str, str]] = {
    "click_through": {"label": "切换鼠标穿透", "hint": "开启后点击直接落到游戏里"},
    "toggle_visible": {
        "label": "显示 / 隐藏 HUD",
        "hint": "热键永远可用，穿透时也能按",
    },
    "opacity_up": {"label": "提高不透明度", "hint": ""},
    "opacity_down": {"label": "降低不透明度", "hint": ""},
    "capture_toggle": {
        "label": "切换截图可见性",
        "hint": "按一下能被截图/录屏拍到，再按一下恢复隐藏",
    },
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "hotkeys": {
        # Ctrl+Alt+O 在部分机器上被其它软件占用（实测会注册失败），默认改用 P
        "click_through": "ctrl+alt+p",
        "toggle_visible": "ctrl+alt+h",
        "opacity_up": "ctrl+alt+up",
        "opacity_down": "ctrl+alt+down",
        # Ctrl+Alt+S / Ctrl+Alt+C 在本机都被占用，改用 X
        "capture_toggle": "ctrl+alt+x",
    },
    "opacity": 92,
    "width": 332,
    "height": 70,
    "pos": None,  # [x, y] 或 null（右上角自动摆放）
    "display_mode": "single",  # single（单屏开 HUD）/ dual（双屏弹网页控制台）
    "hud_enabled": True,  # 是否显示置顶悬浮 HUD
    "auto_capture": True,  # 后端就绪后自动开始持续捕获（显示器 1，除非用户切换）
    "log_to_file": False,  # 是否把运行日志额外写入 playtest/logs/
    "save_settlements": False,  # 独立开关：是否保存本地战报 settlements.jsonl
    "lan_access": True,  # True -> 监听 0.0.0.0 允许同局域网访问；False -> 仅本机 127.0.0.1
    "auto_open_browser": False,  # True -> 启动时自动在本机弹出浏览器控制台（副屏用户可选）
}


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in (override or {}).items():
        if k == "hotkeys" and isinstance(v, dict):
            merged = dict(base.get("hotkeys", {}))
            merged.update(
                {hk: hv for hk, hv in v.items() if hk in DEFAULT_CONFIG["hotkeys"]}
            )
            out["hotkeys"] = merged
        elif k in base:
            out[k] = v
    return out


def load_config() -> Dict[str, Any]:
    """读配置；文件不存在或损坏时返回默认值，不抛异常。"""
    if not CONFIG_PATH.exists():
        return json.loads(json.dumps(DEFAULT_CONFIG))
    try:
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return json.loads(json.dumps(DEFAULT_CONFIG))
        return _merge(DEFAULT_CONFIG, raw)
    except Exception:
        return json.loads(json.dumps(DEFAULT_CONFIG))


def save_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """合并后写回，返回真正落盘的配置。"""
    merged = _merge(DEFAULT_CONFIG, cfg)
    CONFIG_PATH.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return merged


def hotkey_items(cfg: Dict[str, Any]) -> list:
    """给前端用的热键清单（含显示名与说明）。"""
    hk = cfg.get("hotkeys", {})
    return [
        {
            "name": name,
            "label": meta["label"],
            "hint": meta["hint"],
            "value": hk.get(name, DEFAULT_CONFIG["hotkeys"].get(name, "")),
        }
        for name, meta in HOTKEY_META.items()
    ]
