"""In-memory rolling log buffer and sanitized GitHub Issue report exporter."""

from __future__ import annotations

import json
import os
import platform
import threading
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from .paths import runtime_root

SliceMode = Literal["smart", "10m", "20m"]
DEFAULT_RETENTION_SEC = 25 * 60
SMART_WINDOW_HALF_SEC = 5 * 60


@dataclass
class LogEntry:
    ts: float
    level: str
    tag: str
    message: str

    def format_line(self) -> str:
        stamp = datetime.fromtimestamp(self.ts).strftime("%H:%M:%S")
        return f"{stamp} [{self.level}] [{self.tag}] {self.message}"


class RollingLogBuffer:
    """Thread-safe rolling log buffer (keeps at least 25 minutes in memory)."""

    def __init__(self, retention_sec: int = DEFAULT_RETENTION_SEC) -> None:
        self.retention_sec = int(retention_sec)
        self._lock = threading.Lock()
        self._entries: List[LogEntry] = []
        self._log_file: Optional[Path] = None
        self._write_to_file = False

    def set_file_logging(self, enabled: bool, log_dir: Optional[Path] = None) -> None:
        with self._lock:
            self._write_to_file = bool(enabled)
            if enabled and self._log_file is None:
                base = log_dir or (runtime_root() / "playtest" / "logs")
                base.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                self._log_file = base / f"run_{stamp}.log"
                # The user usually enables disk logging *after* the app has
                # already booted.  Backfill the in-memory buffer so the new
                # file contains [BOOT]/[READY]/[HUD] context, not just logs
                # emitted from this moment on.
                self._flush_locked(self._entries)

    def _flush_locked(self, entries: List[LogEntry]) -> None:
        if self._log_file is None or not entries:
            return
        try:
            self._log_file.parent.mkdir(parents=True, exist_ok=True)
            with self._log_file.open("a", encoding="utf-8") as fh:
                for entry in entries:
                    fh.write(entry.format_line() + "\n")
        except OSError:
            pass

    def append(
        self,
        tag: str,
        message: str,
        level: str = "INFO",
        ts: Optional[float] = None,
    ) -> LogEntry:
        now = float(ts if ts is not None else time.time())
        entry = LogEntry(
            ts=now,
            level=str(level or "INFO").upper(),
            tag=str(tag or "APP").upper(),
            message=str(message or "").strip(),
        )
        with self._lock:
            self._entries.append(entry)
            cutoff = now - self.retention_sec
            while self._entries and self._entries[0].ts < cutoff:
                self._entries.pop(0)
            if self._write_to_file and self._log_file is not None:
                try:
                    self._log_file.parent.mkdir(parents=True, exist_ok=True)
                    with self._log_file.open("a", encoding="utf-8") as fh:
                        fh.write(entry.format_line() + "\n")
                except OSError:
                    pass
        return entry

    def recent(self, limit: int = 120) -> List[LogEntry]:
        with self._lock:
            return list(self._entries[-max(1, int(limit)) :])

    def all_entries(self) -> List[LogEntry]:
        with self._lock:
            return list(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


LOG_BUFFER = RollingLogBuffer()


def default_settlement_path() -> Path:
    env_path = str(os.environ.get("ZZZ_SETTLEMENT_LOG", "")).strip()
    if env_path:
        return Path(env_path)
    return runtime_root() / "playtest" / "settlements.jsonl"


def anonymize_settlement_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Strip player nicknames and local filesystem paths from a settlement row."""
    clean = json.loads(json.dumps(row, ensure_ascii=False))
    gt = clean.get("ground_truth")
    if isinstance(gt, dict):
        if gt.get("winner_name"):
            gt["winner_name"] = "匿名玩家"
    debrief = clean.get("debrief")
    if isinstance(debrief, dict):
        if debrief.get("winner_name"):
            debrief["winner_name"] = "匿名玩家"
    if (
        "run_id" in clean
        and isinstance(clean["run_id"], str)
        and ("\\" in clean["run_id"] or "/" in clean["run_id"])
    ):
        clean["run_id"] = Path(clean["run_id"]).name
    return clean


def _parse_recorded_at(raw: Any) -> Optional[float]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw.strip(), fmt).timestamp()
        except ValueError:
            continue
    return None


def compute_time_window(
    entries: List[LogEntry],
    mode: SliceMode,
    now: Optional[float] = None,
) -> Tuple[float, float, str]:
    """Return ``(start_ts, end_ts, human_label)`` for ``smart`` / ``10m`` / ``20m``."""
    cur = float(now if now is not None else time.time())
    if mode == "10m":
        return cur - 10 * 60, cur, "最近 10 分钟"
    if mode == "20m":
        return cur - 20 * 60, cur, "最近 20 分钟"

    # Smart mode: center +/- 5 minutes around the latest ERROR or WARNING.
    err_ts: Optional[float] = None
    for entry in reversed(entries):
        if entry.level in {"ERROR", "WARNING", "WARN"}:
            err_ts = entry.ts
            break
    if err_ts is None:
        return cur - 10 * 60, cur, "智能窗口（未见报错，回退至最近 10 分钟）"
    start_ts = err_ts - SMART_WINDOW_HALF_SEC
    end_ts = min(cur, err_ts + SMART_WINDOW_HALF_SEC)
    stamp = datetime.fromtimestamp(err_ts).strftime("%H:%M:%S")
    return start_ts, end_ts, f"智能报错窗口（锚点 {stamp} ±5 分钟）"


def _client_version() -> str:
    try:
        from importlib.metadata import version

        return version("zzz-bidking-advisor")
    except Exception:
        return "0.5.0-alpha.1"


def export_issue_bundle(
    mode: SliceMode = "smart",
    *,
    entries: Optional[List[LogEntry]] = None,
    settlement_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    config_snapshot: Optional[Dict[str, Any]] = None,
    monitors: Optional[List[Dict[str, Any]]] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Slice logs & anonymized settlements and write a zip bundle for GitHub Issues."""
    cur = float(now if now is not None else time.time())
    source_entries = entries if entries is not None else LOG_BUFFER.all_entries()
    start_ts, end_ts, window_label = compute_time_window(source_entries, mode, now=cur)

    sliced_logs = [e for e in source_entries if start_ts <= e.ts <= end_ts]
    if not sliced_logs and source_entries:
        sliced_logs = source_entries[-40:]

    s_path = settlement_path or default_settlement_path()
    sliced_rows: List[Dict[str, Any]] = []
    if s_path.exists():
        try:
            lines = s_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        parsed_rows: List[Tuple[Optional[float], Dict[str, Any]]] = []
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except ValueError:
                continue
            ts_val = _parse_recorded_at(obj.get("recorded_at"))
            parsed_rows.append((ts_val, obj))
        for ts_val, obj in parsed_rows:
            if ts_val is not None and start_ts <= ts_val <= end_ts:
                sliced_rows.append(anonymize_settlement_row(obj))
        if not sliced_rows and parsed_rows:
            # If the user exported slightly outside the log window, keep at most the latest 1 row.
            latest_ts, latest_obj = parsed_rows[-1]
            if latest_ts is None or (cur - latest_ts) <= 30 * 60:
                sliced_rows.append(anonymize_settlement_row(latest_obj))

    safe_cfg = {}
    for k in (
        "display_mode",
        "hud_enabled",
        "auto_capture",
        "log_to_file",
        "save_settlements",
        "lan_access",
    ):
        if config_snapshot and k in config_snapshot:
            safe_cfg[k] = config_snapshot[k]

    env_info = {
        "client_version": _client_version(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "window_mode": mode,
        "window_label": window_label,
        "window_start": datetime.fromtimestamp(start_ts).strftime("%Y-%m-%d %H:%M:%S"),
        "window_end": datetime.fromtimestamp(end_ts).strftime("%Y-%m-%d %H:%M:%S"),
        "config": safe_cfg,
        "monitors": monitors or [],
        "log_lines": len(sliced_logs),
        "settlement_rows": len(sliced_rows),
    }

    out_base = output_dir or (runtime_root() / "playtest" / "issue_exports")
    out_base.mkdir(parents=True, exist_ok=True)
    zip_name = f"issue_report_{time.strftime('%Y%m%d_%H%M%S', time.localtime(cur))}.zip"
    zip_path = out_base / zip_name

    log_text = "\n".join(e.format_line() for e in sliced_logs) + (
        "\n" if sliced_logs else ""
    )
    settlements_text = "\n".join(
        json.dumps(r, ensure_ascii=False) for r in sliced_rows
    ) + ("\n" if sliced_rows else "")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("logs.txt", log_text.encode("utf-8"))
        zf.writestr("settlements_anonymized.jsonl", settlements_text.encode("utf-8"))
        zf.writestr(
            "env.json",
            json.dumps(env_info, ensure_ascii=False, indent=2).encode("utf-8"),
        )

    tail_warn = next(
        (
            e.format_line()
            for e in reversed(sliced_logs)
            if e.level in {"ERROR", "WARNING", "WARN"}
        ),
        sliced_logs[-1].format_line() if sliced_logs else "无错误日志",
    )
    summary_md = (
        f"- **客户端版本**：`{env_info['client_version']}`\n"
        f"- **系统环境**：`{env_info['os']}`\n"
        f"- **切片范围**：{window_label}（日志 {len(sliced_logs)} 行，脱敏战报 {len(sliced_rows)} 局）\n"
        f"- **最近关键日志**：`{tail_warn}`\n"
        f"- **附件说明**：请将自动打开目录中的 `{zip_name}` 拖入下方 Issue 附件区（已自动剥离 `winner_name` 昵称）。\n"
    )
    return {
        "zip_path": zip_path,
        "summary_md": summary_md,
        "log_count": len(sliced_logs),
        "settlement_count": len(sliced_rows),
        "window_label": window_label,
        "env": env_info,
    }
