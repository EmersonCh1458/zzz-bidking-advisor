"""Read-only smoke check of the full pipeline on the raw recordings.

The default source files are large local recordings; only key frames are
decoded (no writing, clicking, or game interaction).  The script walks a few
timestamps per recording so the tracker can retain venue/player state, then
reports the parsed state, the advice, and per-stage latency.

Usage:
    uv run python research/verify_raw_videos.py
    uv run python research/verify_raw_videos.py --strict
    uv run python research/verify_raw_videos.py --video 全流程一 --times 5,20,120
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2

from zzz_auction.advisor import build_advice, build_final_advice
from zzz_auction.catalog import CollectibleCatalog
from zzz_auction.models import MatchState
from zzz_auction.policy import load_venue_economics
from zzz_auction.predictor import AuctionPredictor
from zzz_auction.vision import BoardVisionParser, MatchStateTracker, _to_720p

RAW_DIR = Path(r"E:\zzzpredictor\zzzraw")


@dataclass(frozen=True)
class Check:
    second: float
    screen: Optional[str] = None
    venue: Optional[str] = None
    players: Optional[Tuple[str, ...]] = None
    contains_player: Optional[str] = None
    final: Optional[bool] = None
    debrief: Optional[bool] = None
    outcome: Optional[str] = None
    box_value: Optional[int] = None
    winner_cost: Optional[int] = None
    winner_profit: Optional[int] = None
    player_pnls: Optional[Tuple[int, int, int, int]] = None


CASES = [
    (
        "全流程一",
        RAW_DIR / "全流程一.mkv",
        [
            Check(
                5.0,
                screen="matching_confirm",
                venue="xingui",
                players=("wanzhou", "miyabi", "nangongyu", "yeshunguang"),
            ),
            Check(20.0, screen="board", venue="xingui"),
            Check(40.0, screen="board", venue="xingui"),
            Check(120.0, final=True),
            Check(
                166.0,
                screen="debrief",
                debrief=True,
                outcome="won",
                box_value=2_544_900,
                winner_cost=1_308_600,
                winner_profit=1_236_300,
                player_pnls=(1_236_300, -50_000, -50_000, -211_200),
            ),
        ],
    ),
    (
        "全流程二",
        RAW_DIR / "全流程二.mkv",
        [
            Check(10.0, screen="board", venue="xingui"),
            Check(
                11.0,
                venue="xingui",
                players=("wanzhou", "kafka", "yeshunguang", "yeshunguang"),
            ),
            Check(540.0, final=True, venue="xingui"),
            Check(
                277.0,
                screen="debrief",
                debrief=True,
                outcome="lost",
                box_value=1_403_350,
                winner_cost=2_316_400,
                winner_profit=-913_050,
                player_pnls=(156_462, -913_050, 155_862, 155_262),
            ),
            Check(
                594.0,
                screen="debrief",
                debrief=True,
                outcome="lost",
                box_value=6_502_200,
                winner_cost=6_352_000,
                winner_profit=150_200,
                player_pnls=(-132_000, 150_200, -147_000, -100_000),
            ),
            Check(
                601.0, screen="matching_confirm", venue="fuhao", contains_player="ellen"
            ),
            Check(
                870.0,
                screen="debrief",
                debrief=True,
                outcome="lost",
                box_value=3_307_100,
                winner_cost=4_272_000,
                winner_profit=-964_900,
                player_pnls=(105_225, -964_900, 93_225, 109_225),
            ),
        ],
    ),
]


def _read_second(cap: cv2.VideoCapture, second: float):
    cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000.0)
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return _to_720p(frame)


def _signature(state: MatchState) -> str:
    return json.dumps(
        {
            "venue": state.venue,
            "round": state.round_num,
            "board": [
                (
                    b.r0,
                    b.c0,
                    b.r1,
                    b.c1,
                    b.has_outline,
                    b.quality,
                    b.category_id,
                    b.exact_item_id,
                )
                for b in state.board_items
            ],
            "clues": state.clues.model_dump(),
        },
        sort_keys=True,
        default=str,
    )


def _players(state: MatchState) -> List[Dict[str, Any]]:
    return [
        {
            "seat": p.seat,
            "slug": p.character_slug,
            "name": p.character_name,
            "score": round(p.avatar_score, 3),
            "source": p.match_source,
            "warnings": p.warnings,
        }
        for p in state.players
    ]


def _summarize(
    name: str,
    second: float,
    state: MatchState,
    prediction,
    advice,
    timings: Dict[str, float],
) -> Dict[str, Any]:
    fb = (advice or {}).get("final_bid") or {}
    debrief = state.debrief
    return {
        "video": name,
        "second": second,
        "screen": state.screen_type,
        "venue": state.venue,
        "round": state.round_num,
        "phase": state.phase,
        "countdown_sec": state.countdown_sec,
        "board_items": len(state.board_items),
        "sunk_cost": state.sunk_cost,
        "players": _players(state),
        "advice_banner": (advice or {}).get("phase_banner"),
        "final_action": fb.get("action"),
        "final_instruction": fb.get("instruction"),
        "debrief": (
            {
                "outcome": debrief.outcome,
                "winner_name": debrief.winner_name,
                "box_value": debrief.box_value,
                "winner_cost": debrief.winner_cost,
                "winner_profit": debrief.winner_profit,
                "player_pnls": debrief.player_pnls,
                "quality_counts": debrief.quality_counts,
                "is_complete": debrief.is_complete,
            }
            if debrief
            else None
        ),
        "timings_ms": {k: round(v, 1) for k, v in timings.items()},
    }


def _check(row: Dict[str, Any], check: Check) -> List[str]:
    errors: List[str] = []
    if check.screen and row["screen"] != check.screen:
        errors.append(f"screen={row['screen']} != {check.screen}")
    if check.venue and row["venue"] != check.venue:
        errors.append(f"venue={row['venue']} != {check.venue}")
    slugs = tuple(p["slug"] for p in row["players"])
    if check.players and slugs != check.players:
        errors.append(f"players={slugs} != {check.players}")
    if check.contains_player and check.contains_player not in slugs:
        errors.append(f"players={slugs} missing {check.contains_player}")
    if check.final is True:
        if row["phase"] not in ("最终拍卖", "出价阶段") and row["round"] < 5:
            errors.append(f"not final: phase={row['phase']} round={row['round']}")
        if not row["final_action"]:
            errors.append("no final advice")
    gt = row.get("debrief")
    if check.debrief is True:
        if not gt:
            errors.append("debrief ground truth missing")
        elif not gt.get("is_complete"):
            errors.append(f"debrief incomplete: {gt}")
    if gt:
        if check.outcome and gt.get("outcome") != check.outcome:
            errors.append(f"outcome={gt.get('outcome')} != {check.outcome}")
        for field in ("box_value", "winner_cost", "winner_profit"):
            expected = getattr(check, field)
            if expected is not None and gt.get(field) != expected:
                errors.append(f"{field}={gt.get(field)} != {expected}")
        if check.player_pnls is not None:
            actual = gt.get("player_pnls") or {}
            expected_pnls = {
                f"{seat}P": value
                for seat, value in enumerate(check.player_pnls, start=1)
            }
            if actual != expected_pnls:
                errors.append(f"player_pnls={actual} != {expected_pnls}")
    return errors


def verify_case(
    name: str,
    path: Path,
    checks: Sequence[Check],
    n_sim: int,
    strict: bool,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows: List[Dict[str, Any]] = []
    errors: List[str] = []
    if not path.is_file():
        return rows, [f"{path} 不存在"]
    parser = BoardVisionParser()
    tracker = MatchStateTracker(parser)
    predictor = AuctionPredictor(CollectibleCatalog())
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return rows, [f"无法打开 {path}"]
    last_pred = None
    last_sig: Optional[str] = None
    try:
        for check in checks:
            frame = _read_second(cap, check.second)
            if frame is None:
                errors.append(f"{name} t={check.second}s 读取失败")
                continue
            # These recordings contain several complete matches and the smoke
            # check jumps straight from one debrief to the next.  The live
            # tracker normally sees a matching/auction transition in between;
            # reset here so the stabilizer latch does not leak across matches.
            if check.screen == "debrief" and rows and rows[-1]["screen"] == "debrief":
                tracker.reset()
                # Keep debrief detection enabled for the next standalone
                # debrief sample; a fresh match would normally do this via the
                # preceding auction screen.
                tracker.state.screen_type = "debrief"
            t0 = time.perf_counter()
            # The tracker commits a roster only after two consecutive frames
            # agree on it, so feed the keyframe twice.  The second pass hits the
            # OCR patch cache, so it costs almost nothing.
            tracker.update(frame)
            state = tracker.update(frame)
            update_ms = (time.perf_counter() - t0) * 1000.0
            econ = load_venue_economics(state.venue)
            pred = None
            predict_ms = 0.0
            if state.in_auction:
                sig = _signature(state)
                if last_pred is None or sig != last_sig:
                    t0 = time.perf_counter()
                    pred = predictor.predict(state, n_sim=n_sim)
                    predict_ms = (time.perf_counter() - t0) * 1000.0
                    last_pred = pred
                    last_sig = sig
                else:
                    pred = last_pred
            t0 = time.perf_counter()
            is_final = state.phase in ("最终拍卖", "出价阶段") or state.round_num >= 5
            if is_final and pred is not None and last_sig == _signature(state):
                advice = build_final_advice(state, pred, econ)
            else:
                advice = build_advice(state, pred, econ)
            advice_ms = (time.perf_counter() - t0) * 1000.0
            row = _summarize(
                name,
                check.second,
                state,
                pred,
                advice,
                {
                    "update": update_ms,
                    "predict": predict_ms,
                    "advice": advice_ms,
                    "final_parse": tracker.last_final_parse_ms,
                },
            )
            row["prediction"] = (
                {
                    "expected_total": pred.expected_total,
                    "p25": pred.p25,
                    "p50": pred.p50,
                    "p75": pred.p75,
                    "items": len(pred.item_estimates),
                }
                if pred
                else None
            )
            rows.append(row)
            print(
                f"[{name}] t={check.second:6.1f}s screen={row['screen']:<17} "
                f"venue={row['venue']:<7} R{row['round']} {row['phase'] or '-'} "
                f"board={row['board_items']} sunk={row['sunk_cost']}"
            )
            print(
                "   players: "
                + ", ".join(
                    f"{p['seat']}P={p['slug'] or '未识别'}({p['score']}"
                    f"{'/' + p['source'] if p.get('source') else ''})"
                    for p in row["players"]
                )
            )
            if row.get("debrief"):
                gt = row["debrief"]
                print(
                    f"   debrief: {gt['outcome']} {gt['winner_name']!r} "
                    f"box={gt['box_value']} cost={gt['winner_cost']} "
                    f"profit={gt['winner_profit']} complete={gt['is_complete']} "
                    f"quality={gt['quality_counts']} pnls={gt['player_pnls']}"
                )
            print(
                f"   advice: {row['advice_banner']} | final={row['final_action']} "
                f"{row['final_instruction'] or ''}"
            )
            print(
                "   timing: update={update:.1f}ms predict={predict:.1f}ms "
                "final_parse={final:.1f}ms advice={advice:.1f}ms".format(
                    update=row["timings_ms"]["update"],
                    predict=row["timings_ms"]["predict"],
                    final=row["timings_ms"]["final_parse"],
                    advice=row["timings_ms"]["advice"],
                )
            )
            errors.extend(f"{name} t={check.second}s: {e}" for e in _check(row, check))

        # The last frame of a final-auction case: prove the cached-prediction
        # path only re-reads the bid panel and advice.
        if (
            rows
            and rows[-1]["screen"] != "debrief"
            and (
                rows[-1]["phase"] in ("最终拍卖", "出价阶段") or rows[-1]["round"] >= 5
            )
        ):
            last = checks[-1].second
            frame = _read_second(cap, last + 0.5)
            if frame is not None:
                t0 = time.perf_counter()
                state = tracker.update(frame)
                update_ms = (time.perf_counter() - t0) * 1000.0
                t0 = time.perf_counter()
                advice = build_final_advice(
                    state,
                    last_pred,
                    load_venue_economics(state.venue),
                )
                advice_ms = (time.perf_counter() - t0) * 1000.0
                print(
                    f"[{name}] cache check t={last + 0.5:.1f}s: "
                    f"update={update_ms:.1f}ms advice={advice_ms:.1f}ms "
                    f"final_parse={tracker.last_final_parse_ms:.1f}ms"
                )
    finally:
        cap.release()

    if errors and strict:
        return rows, errors
    return rows, errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", choices=[c[0] for c in CASES] + ["all"], default="all")
    ap.add_argument("--times", help="逗号分隔的秒数；覆盖该视频默认检查点")
    ap.add_argument("--n-sim", type=int, default=600)
    ap.add_argument("--strict", action="store_true", help="关键帧不符时返回非零")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args()

    selected = [c for c in CASES if args.video in ("all", c[0])]
    all_rows: List[Dict[str, Any]] = []
    all_errors: List[str] = []
    for name, path, checks in selected:
        if args.times:
            seconds = [float(x) for x in args.times.split(",") if x.strip()]
            checks = [Check(s) for s in seconds]
        rows, errors = verify_case(name, path, checks, args.n_sim, args.strict)
        all_rows.extend(rows)
        all_errors.extend(errors)
    if args.json:
        print(
            json.dumps(
                {"rows": all_rows, "errors": all_errors}, ensure_ascii=False, indent=2
            )
        )
    if all_errors:
        print("\n校验问题:")
        for err in all_errors:
            print(" -", err)
        return 1 if args.strict else 0
    print("\n全部关键帧通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
