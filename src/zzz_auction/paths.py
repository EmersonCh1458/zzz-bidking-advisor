"""Resolve bundled read-only resources and user-writable runtime files.

Supports both editable/source runs and PyInstaller frozen builds (--onedir).
"""

from __future__ import annotations

import sys
from pathlib import Path


def resource_root() -> Path:
    """Return the root directory containing read-only ``data/`` assets."""
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "data").is_dir():
            return exe_dir
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return exe_dir
    return Path(__file__).resolve().parents[2]


def runtime_root() -> Path:
    """Return the root directory for user-writable configs, caches, and logs."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]
