"""低频限频异常日志工具。

视觉解析与 HUD 渲染位于热路径，单个异常不应导致整帧失败；但完全静默的
``except ...: pass`` 会让丢帧现场难以排查。这里提供按 key 限频写入现有
``LOG_BUFFER`` 的轻量实现，并记录累计失败次数供诊断包/测试使用。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Dict, Tuple

_LOCK = threading.Lock()
_THROTTLE_STATE: Dict[str, Tuple[float, int]] = {}
_FAILURE_COUNTS: Dict[str, int] = {}


def log_throttled(
    tag: str,
    key: str,
    message: str,
    *,
    level: str = "WARN",
    interval_sec: float = 10.0,
    now: float | None = None,
) -> bool:
    """按 ``key`` 限频记录一次异常日志；返回本次是否真正写入了日志。

    每次调用都会累计失败次数，即使日志因限频被抑制。累计次数会在下一次
    放行日志时附在消息末尾，便于看到被抑制的频次。
    """
    current = time.monotonic() if now is None else float(now)
    with _LOCK:
        _FAILURE_COUNTS[key] = _FAILURE_COUNTS.get(key, 0) + 1
        last_ts, suppressed = _THROTTLE_STATE.get(key, (0.0, 0))
        if last_ts > 0.0 and current - last_ts < max(0.0, float(interval_sec)):
            _THROTTLE_STATE[key] = (last_ts, suppressed + 1)
            return False
        _THROTTLE_STATE[key] = (current, 0)

    suffix = f"（此前限频抑制 {suppressed} 次）" if suppressed else ""
    full_message = f"{message}{suffix}"
    try:
        from .issue_export import LOG_BUFFER

        LOG_BUFFER.append(tag, full_message, level=level)
    except Exception as log_exc:  # LOG_BUFFER 自身不可用时退回标准 logging
        try:
            logging.getLogger(f"zzz_auction.{tag.lower()}").warning(
                "%s (LOG_BUFFER 写入失败: %s)", full_message, log_exc
            )
        except Exception:
            return False
    return True


def get_failure_count(key: str) -> int:
    """返回某个限频 key 的累计失败次数。"""
    with _LOCK:
        return int(_FAILURE_COUNTS.get(key, 0))


def get_failure_counts() -> Dict[str, int]:
    """返回所有限频 key 的累计失败次数快照。"""
    with _LOCK:
        return dict(_FAILURE_COUNTS)


def reset_throttled_logs() -> None:
    """仅用于测试：清空限频状态与失败计数。"""
    with _LOCK:
        _THROTTLE_STATE.clear()
        _FAILURE_COUNTS.clear()
