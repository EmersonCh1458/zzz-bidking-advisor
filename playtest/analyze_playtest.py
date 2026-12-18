"""Offline summary for playtest/settlements.jsonl.

The script only reads local JSONL; it never captures the game or trains
anything.  Run it with the project's existing virtualenv:

    .venv\\Scripts\\python.exe playtest\\analyze_playtest.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def _number(value: Any) -> Optional[float]:
    try:
        if value is None or isinstance(value, bool):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _load(path: Path) -> List[dict]:
    rows: List[dict] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _fmt(value: Optional[float], digits: int = 0) -> str:
    if value is None:
        return "n/a"
    if digits <= 0:
        return f"{value:,.0f}"
    return f"{value:,.{digits}f}"


def _quality_counts(raw: Any) -> Dict[int, int]:
    counts: Dict[int, int] = {}
    if not isinstance(raw, dict):
        return counts
    for key, value in raw.items():
        try:
            quality = int(key)
            count = int(value)
        except (TypeError, ValueError):
            continue
        if 1 <= quality <= 5 and count > 0:
            counts[quality] = count
    return counts


def _avatar_scores(row: dict) -> Iterable[float]:
    trajectory = row.get("trajectory")
    if not isinstance(trajectory, list):
        return
    for snapshot in trajectory:
        if not isinstance(snapshot, dict):
            continue
        players = snapshot.get("players")
        if not isinstance(players, list):
            continue
        for player in players:
            if not isinstance(player, dict):
                continue
            score = _number(player.get("avatar_score"))
            if score is not None and score > 0:
                yield score


def _error_value(row: dict) -> Optional[float]:
    metrics = row.get("error_metrics")
    if isinstance(metrics, dict):
        value = _number(metrics.get("pred_vs_truth_diff"))
        if value is not None:
            return value
    truth = row.get("ground_truth")
    prediction = row.get("final_prediction")
    if isinstance(truth, dict) and isinstance(prediction, dict):
        expected = _number(prediction.get("expected_total"))
        box = _number(truth.get("box_value"))
        if expected is not None and box:
            return expected - box
    return None


def _box_value(row: dict) -> Optional[float]:
    truth = row.get("ground_truth")
    if isinstance(truth, dict):
        return _number(truth.get("box_value"))
    return None


def _is_complete_truth(row: dict) -> bool:
    truth = row.get("ground_truth")
    return isinstance(truth, dict) and bool(truth.get("is_complete"))


def _expected_total(row: dict) -> Optional[float]:
    prediction = row.get("final_prediction")
    if isinstance(prediction, dict):
        value = _number(prediction.get("expected_total"))
        if value is not None:
            return value
    return None


def _is_bid_action(action: Any) -> bool:
    return str(action or "").strip().lower() in (
        "raise",
        "hold",
        "bid",
        "rebid",
        "stay",
        "lead",
    )


def _counterfactual_ppg_stats(
    rows: List[dict],
) -> tuple[int, int, List[dict], List[dict]]:
    """Complete-truth counterfactual PnL comparison (PPG vs last auction)."""
    compared = 0
    disagreed = 0
    avoided_losses: List[dict] = []
    caught_gains: List[dict] = []
    for row in rows:
        if not _is_complete_truth(row):
            continue
        fa = row.get("final_advice")
        fb = fa.get("final_bid") if isinstance(fa, dict) else None
        if not isinstance(fb, dict):
            continue
        ppg = fb.get("ppg_shadow")
        last_auc = row.get("last_auction_bid") or fb.get("last_auction_bid")
        if not isinstance(ppg, dict) or not isinstance(last_auc, dict):
            continue
        ppg_act = str(ppg.get("action") or "").strip()
        base_act = str(last_auc.get("action") or "").strip()
        if not ppg_act or not base_act:
            continue
        compared += 1
        if ppg_act.lower() == base_act.lower():
            continue
        disagreed += 1
        box = _box_value(row)
        truth = row.get("ground_truth")
        winner_cost = (
            _number(truth.get("winner_cost")) if isinstance(truth, dict) else None
        )
        if box is None or winner_cost is None:
            continue
        detail = {
            "match_id": row.get("match_id", "?"),
            "E[V]": _expected_total(row),
            "est_value": _number(ppg.get("est_value")),
            "box_value": box,
            "winner_cost": winner_cost,
            "ppg_action": ppg_act,
            "baseline_action": base_act,
        }
        ppg_bids = _is_bid_action(ppg_act)
        base_bids = _is_bid_action(base_act)
        if (not ppg_bids) and base_bids and winner_cost > box:
            avoided_losses.append(detail)
        elif ppg_bids and (not base_bids) and box > winner_cost:
            caught_gains.append(detail)
    return compared, disagreed, avoided_losses, caught_gains


def _anomalies(row: dict, diff: Optional[float]) -> List[str]:
    issues: List[str] = []
    truth = row.get("ground_truth")
    if not isinstance(truth, dict):
        issues.append("无结算真值")
        return issues
    if not truth.get("is_complete"):
        issues.append("真值未完成")
    metrics = row.get("error_metrics")
    if isinstance(metrics, dict) and metrics.get("fallback"):
        issues.append("离场兜底写入")
    box = _number(truth.get("box_value"))
    if box and diff is not None and abs(diff) / box > 0.20:
        issues.append(f"估值偏差 {abs(diff) / box * 100:.1f}% > 20%")
    if isinstance(metrics, dict):
        delta = _number(metrics.get("quality_count_delta"))
        if delta not in (None, 0):
            issues.append(f"品质件数差 {delta:+.0f}")
    seat_pnls = truth.get("player_pnls")
    if not isinstance(seat_pnls, dict) or len(seat_pnls) < 4:
        issues.append("1P~4P 盈亏不完整")
    return issues


def summarize(rows: List[dict]) -> None:
    if not rows:
        print("暂无实机测试数据。")
        print(
            "先运行 playtest/启动测试收集.bat，结算后会写入 playtest/settlements.jsonl。"
        )
        return

    match_ids = [str(row.get("match_id", "")) for row in rows]
    unique_matches = len({m for m in match_ids if m})
    run_ids = sorted({str(row.get("run_id", "")) for row in rows if row.get("run_id")})
    print("=== 实机测试汇总 ===")
    print(f"记录行数: {len(rows)}")
    print(f"唯一对局: {unique_matches}")
    print(f"run_id: {', '.join(run_ids) if run_ids else '（未设置）'}")

    complete_rows = [row for row in rows if _is_complete_truth(row)]
    incomplete_count = len(rows) - len(complete_rows)
    errors = [e for e in (_error_value(row) for row in complete_rows) if e is not None]
    abs_errors = [abs(e) for e in errors]
    print("\n=== 估值误差 ===")
    if errors:
        print(f"有效样本数: {len(errors)}（已排除未完成真值 {incomplete_count} 局）")
        print(f"MAE: {_fmt(statistics.fmean(abs_errors))}")
        print(f"中位绝对误差: {_fmt(statistics.median(abs_errors))}")
        print(f"平均有符号误差: {_fmt(statistics.fmean(errors))}")
        pct = []
        for row in complete_rows:
            diff = _error_value(row)
            box = _box_value(row)
            if diff is not None and box and box > 0:
                pct.append(abs(diff) / box * 100.0)
        if pct:
            print(f"平均绝对百分比误差: {statistics.fmean(pct):.2f}%")
    else:
        print(f"暂无已完成真值的可计算样本（未完成真值 {incomplete_count} 局）。")

    print("\n=== 各场馆真实品质分布 ===")
    quality_names = {1: "C", 2: "B", 3: "A", 4: "S", 5: "Z"}
    by_venue: Dict[str, Counter] = defaultdict(Counter)
    venue_boxes: Dict[str, List[float]] = defaultdict(list)
    for row in rows:
        truth = row.get("ground_truth")
        if not isinstance(truth, dict):
            continue
        venue = str(row.get("venue", "unknown"))
        by_venue[venue].update(_quality_counts(truth.get("quality_counts")))
        box = _box_value(row) if _is_complete_truth(row) else None
        if box:
            venue_boxes[venue].append(box)
    if by_venue:
        for venue in sorted(by_venue):
            counts = by_venue[venue]
            parts = [
                f"{quality_names[q]}={counts.get(q, 0)}"
                for q in sorted(quality_names)
                if counts.get(q, 0) > 0
            ]
            boxes_text = ""
            if venue_boxes[venue]:
                boxes_text = f" | 平均总价 {_fmt(statistics.fmean(venue_boxes[venue]))}"
            print(
                f"{venue}: "
                + (", ".join(parts) if parts else "无品质计数")
                + boxes_text
            )
    else:
        print("暂无 quality_counts（保守计数在不可靠时会留空）。")

    print("\n=== 角色识别置信度 ===")
    scores = [score for row in rows for score in _avatar_scores(row)]
    if scores:
        low = sum(1 for score in scores if score < 0.50)
        print(f"样本数: {len(scores)}")
        print(f"平均 avatar_score: {statistics.fmean(scores):.3f}")
        print(f"最低: {min(scores):.3f}")
        print(f"低于 0.50: {low} / {len(scores)}")
    else:
        print("暂无角色置信度记录。")

    print("\n=== PPG Shadow 实机统计 ===")
    ppg_actions: Counter = Counter()
    ppg_guard = 0
    ppg_s2_warn: Counter = Counter()
    ppg_compared = 0
    ppg_agreed = 0
    for row in rows:
        fa = row.get("final_advice")
        fb = fa.get("final_bid") if isinstance(fa, dict) else None
        if not isinstance(fb, dict):
            continue
        ppg = fb.get("ppg_shadow")
        if not isinstance(ppg, dict) or not ppg.get("action"):
            continue
        ppg_act = str(ppg.get("action"))
        ppg_actions[ppg_act] += 1
        if ppg.get("guard_triggered"):
            ppg_guard += 1
        s2_w = str(ppg.get("s2_warning") or "").strip()
        if s2_w:
            ppg_s2_warn[s2_w] += 1
        last_auc = row.get("last_auction_bid") or fb.get("last_auction_bid")
        if isinstance(last_auc, dict) and last_auc.get("action"):
            ppg_compared += 1
            if str(last_auc.get("action")) == ppg_act:
                ppg_agreed += 1
    if ppg_actions:
        act_summary = ", ".join(f"{k}={v}" for k, v in sorted(ppg_actions.items()))
        print(f"有效局数: {sum(ppg_actions.values())} ({act_summary})")
        print(
            f"低保底护栏触发: {ppg_guard} | S2 预警: {dict(ppg_s2_warn) if ppg_s2_warn else '无'}"
        )
        if ppg_compared:
            print(
                f"与终局主建议动作一致: {ppg_agreed} / {ppg_compared} ({ppg_agreed / ppg_compared * 100:.1f}%)"
            )
    else:
        print("暂无 PPG Shadow 落盘记录。")

    cf_compared, cf_disagreed, avoided, caught = _counterfactual_ppg_stats(rows)
    print(
        f"完整真值反事实对比: {cf_compared} 局 | 动作分歧 {cf_disagreed} 局 | "
        f"避坑 {len(avoided)} 局 | 抓漏 {len(caught)} 局"
    )
    for tag, details in (("避坑", avoided), ("抓漏", caught)):
        for item in details:
            print(
                f"  [{tag}] match_id={item['match_id']} "
                f"E[V]={_fmt(item['E[V]'])} "
                f"est_value={_fmt(item['est_value'])} "
                f"box_value={_fmt(item['box_value'])} "
                f"winner_cost={_fmt(item['winner_cost'])} "
                f"| ppg={item['ppg_action']} vs last={item['baseline_action']}"
            )

    print("\n=== 异常局提示 ===")
    anomaly_count = 0
    for row in rows:
        diff = _error_value(row)
        issues = _anomalies(row, diff)
        if not issues:
            continue
        anomaly_count += 1
        print(
            f"{row.get('match_id', '?')} [{row.get('venue', '?')}]: "
            + "；".join(issues)
        )
    if anomaly_count == 0:
        print("未发现异常。")


def main() -> int:
    parser = argparse.ArgumentParser(description="汇总实机测试 settlements.jsonl")
    parser.add_argument(
        "--path",
        type=Path,
        default=Path(__file__).resolve().parent / "runs" / "settlements.jsonl",
        help="settlements.jsonl 路径",
    )
    args = parser.parse_args()
    try:
        rows = _load(args.path)
    except OSError as exc:
        print(f"读取失败: {exc}", file=sys.stderr)
        return 1
    summarize(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
