"""Run the normal HUD entrypoint and tee stdout/stderr to a UTF-8 log.

This helper is intentionally small and dependency-free: playtest batches must
work with the existing .venv without touching uv.lock or installing packages.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _write_terminal(line: str) -> None:
    """Write to the console without ever raising UnicodeEncodeError."""
    stream = getattr(sys.stdout, "buffer", None)
    if stream is None:
        try:
            print(line, end="")
        except UnicodeEncodeError:
            print(line.encode("ascii", "replace").decode("ascii"), end="")
        return
    encoding = sys.stdout.encoding or "utf-8"
    stream.write(line.encode(encoding, errors="replace"))
    stream.flush()


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    log_path = os.environ.get("ZZZ_PLAYTEST_LOG", "")
    if not log_path:
        log_dir = root / "playtest" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = str(log_dir / "run_manual.log")
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    visible = os.environ.get("ZZZ_HUD_CAPTURE_VISIBLE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    _write_terminal(f"[playtest] log: {log_file}\n")
    if visible:
        _write_terminal(
            "[playtest] !!! HUD 对截图可见：请把悬浮窗放到盘面识别区外侧 "
            "（建议 1080p 左侧空白约 x=250,y=250），不要盖住左侧玩家栏、"
            "顶部状态栏、右侧线索卡和底部终拍/结算区域。\n"
        )
    else:
        _write_terminal("[playtest] HUD 默认对截图不可见（防遮挡识别）。\n")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("ZZZ_PLAYTEST_MODE", "1")

    command = [
        sys.executable,
        "-u",
        "-m",
        "zzz_auction.cli",
        "--overlay",
        *sys.argv[1:],
    ]
    _write_terminal("[playtest] command: " + " ".join(command) + "\n")

    with log_file.open("w", encoding="utf-8", errors="replace", newline="\n") as log:
        process = subprocess.Popen(
            command,
            cwd=str(root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                _write_terminal(line)
            returncode = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                returncode = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                returncode = process.wait()
            log.write("\n[playtest] interrupted by user\n")
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
