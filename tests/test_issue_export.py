import json
import zipfile
from datetime import datetime

from zzz_auction import issue_export
from zzz_auction.config import DEFAULT_CONFIG, _merge


def test_config_decouples_log_and_settlement_flags():
    assert DEFAULT_CONFIG["display_mode"] == "single"
    assert DEFAULT_CONFIG["hud_enabled"] is True
    assert DEFAULT_CONFIG["auto_capture"] is True
    assert DEFAULT_CONFIG["log_to_file"] is False
    assert DEFAULT_CONFIG["save_settlements"] is False
    merged = _merge(DEFAULT_CONFIG, {"save_settlements": True, "display_mode": "dual"})
    assert merged["save_settlements"] is True
    assert merged["log_to_file"] is False
    assert merged["display_mode"] == "dual"


def test_enabling_file_logging_backfills_existing_memory(tmp_path):
    buffer = issue_export.RollingLogBuffer()
    buffer.append("BOOT", "app starting")
    buffer.append("READY", "backend ready")
    buffer.set_file_logging(True, log_dir=tmp_path)
    buffer.append("CAPTURE", "after toggle")

    files = list(tmp_path.glob("run_*.log"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert "[BOOT] app starting" in text
    assert "[READY] backend ready" in text
    assert text.index("[BOOT]") < text.index("[READY]") < text.index("[CAPTURE]")


def test_time_window_modes_10m_20m_and_smart():
    now = 1_700_000_000.0
    entries = [
        issue_export.LogEntry(ts=now - 1100, level="INFO", tag="MATCH", message="old"),
        issue_export.LogEntry(ts=now - 800, level="ERROR", tag="OCR", message="boom"),
        issue_export.LogEntry(ts=now - 120, level="INFO", tag="PREDICT", message="ok"),
    ]
    s10, e10, _ = issue_export.compute_time_window(entries, "10m", now=now)
    assert (s10, e10) == (now - 600, now)

    s20, e20, _ = issue_export.compute_time_window(entries, "20m", now=now)
    assert (s20, e20) == (now - 1200, now)

    ss, es, label = issue_export.compute_time_window(entries, "smart", now=now)
    assert ss == (now - 800) - 300
    assert es == (now - 800) + 300
    assert "±5 分钟" in label

    # No error/warning falls back to 10m
    no_err = [
        issue_export.LogEntry(ts=now - 120, level="INFO", tag="MATCH", message="ok")
    ]
    s_fb, e_fb, label_fb = issue_export.compute_time_window(no_err, "smart", now=now)
    assert (s_fb, e_fb) == (now - 600, now)
    assert "回退至最近 10 分钟" in label_fb


def test_export_issue_bundle_slices_and_anonymizes_winner(tmp_path):
    now = 1_700_000_000.0
    entries = [
        issue_export.LogEntry(
            ts=now - 1500, level="INFO", tag="MATCH", message="too_old"
        ),
        issue_export.LogEntry(
            ts=now - 700, level="WARNING", tag="WARN", message="fioni_risk"
        ),
        issue_export.LogEntry(
            ts=now - 500, level="INFO", tag="PREDICT", message="near_warn"
        ),
        issue_export.LogEntry(
            ts=now - 30, level="INFO", tag="SETTLE", message="latest"
        ),
    ]
    settle_file = tmp_path / "settlements.jsonl"
    old_ts = datetime.fromtimestamp(now - 1500).strftime("%Y-%m-%dT%H:%M:%S")
    hit_ts = datetime.fromtimestamp(now - 600).strftime("%Y-%m-%dT%H:%M:%S")
    rows = [
        {
            "match_id": "m_old",
            "recorded_at": old_ts,
            "ground_truth": {"winner_name": "秘密玩家A", "box_value": 1000000},
        },
        {
            "match_id": "m_hit",
            "recorded_at": hit_ts,
            "run_id": r"C:\Users\secret\run_1",
            "ground_truth": {"winner_name": "路人昵称B", "box_value": 2500000},
        },
    ]
    settle_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    out = issue_export.export_issue_bundle(
        "smart",
        entries=entries,
        settlement_path=settle_file,
        output_dir=tmp_path / "exports",
        config_snapshot={"display_mode": "single", "save_settlements": True},
        now=now,
    )
    assert out["log_count"] == 2
    assert out["settlement_count"] == 1
    with zipfile.ZipFile(out["zip_path"], "r") as zf:
        logs = zf.read("logs.txt").decode("utf-8")
        assert "fioni_risk" in logs
        assert "near_warn" in logs
        assert "too_old" not in logs
        s_txt = zf.read("settlements_anonymized.jsonl").decode("utf-8")
        assert "路人昵称B" not in s_txt
        assert "匿名玩家" in s_txt
        assert r"C:\Users\secret" not in s_txt
