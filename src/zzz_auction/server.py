from __future__ import annotations

import json
import os
import statistics
import threading
import time
import uuid
from pathlib import Path
from typing import Any, List, Optional

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .advisor import (
    build_advice,
    build_final_advice,
    build_settlement_record,
    record_settlement,
)
from .capture import ScreenCaptureWorker, list_monitors
from .catalog import CollectibleCatalog, VENUE_PROFILES
from .characters import load_characters
from .config import hotkey_items, load_config, save_config
from .issue_export import LOG_BUFFER, default_settlement_path
from .models import (
    CATEGORY_NAMES,
    LABEL_TO_QUALITY,
    MatchState,
    PredictionResult,
    QUALITY_LABELS,
    StatRow,
)
from .policy import load_venue_economics
from .predictor import AuctionPredictor, is_transient_prediction_drop
from .vision import BoardVisionParser, MatchStateTracker

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="ZZZ Bidking Advisor")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AppEngine:
    def __init__(self) -> None:
        self.catalog = CollectibleCatalog()
        self.parser = BoardVisionParser()
        self.tracker = MatchStateTracker(self.parser)
        self.predictor = AuctionPredictor(self.catalog)
        try:
            self.characters = load_characters()
        except Exception:
            self.characters = {}
        self._economics: dict = {}
        self._compute_lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self.last_prediction: Optional[PredictionResult] = None
        self.last_predict_ms: float = 0.0
        self._pred_signature: Optional[str] = None
        self._prediction_context: tuple = ("", 0)
        self._prediction_hold_streak: int = 0
        self._prediction_hold_logged: bool = False
        self._parse_low_streak: int = 0
        self._parse_low_logged: bool = False
        self._match_warning_keys: set[str] = set()
        self._last_update_ms: float = 0.0
        self._last_advice_ms: float = 0.0
        self._last_fast_final = False
        self._last_capture_ms: float = 0.0
        self._last_frame_age_ms: float = 0.0
        self._last_total_ms: float = 0.0
        self._last_ocr_stats: dict = {}
        self._timing_samples: List[dict] = []
        self._last_timing_print = 0.0
        self._state_snapshot: dict = self.tracker.state.model_dump()
        self._pred_snapshot: Optional[dict] = None
        self._advice_snapshot: dict = self._build_advice(self.tracker.state, None)
        self._init_tracking_state()
        self.worker = ScreenCaptureWorker(
            on_frame=self._on_frame, monitor_index=1, interval_sec=1.0
        )

    def _init_tracking_state(self) -> None:
        self._match_trajectory: List[dict] = []
        self._match_id: str = ""
        self._trajectory_signature: str = ""
        self._last_screen_type: str = ""
        self._last_round: int = 0
        self._last_debrief_gt = None
        self._last_debrief_state: Optional[MatchState] = None
        self._final_prediction: Optional[PredictionResult] = None
        self._final_advice: Optional[dict] = None
        if not hasattr(self, "_run_id"):
            self._run_id = os.environ.get("ZZZ_PLAYTEST_RUN_ID", "")
        self._settlement_recorded = False
        self._pending_settlement_row: Optional[dict] = None
        self._match_seq = 0
        self._saw_matching_confirm = False

    def _new_match_id(self) -> str:
        self._match_seq += 1
        return "match_{}_{}_{:04d}".format(
            time.strftime("%Y%m%d_%H%M%S"), uuid.uuid4().hex[:8], self._match_seq
        )

    def _economics_for(self, venue: str):
        if venue not in self._economics:
            self._economics[venue] = load_venue_economics(venue)
        return self._economics[venue]

    def _build_advice(
        self,
        state: MatchState,
        pred: Optional[PredictionResult],
        fast_final: bool = False,
    ) -> dict:
        try:
            econ = self._economics_for(state.venue)
            if fast_final and pred is not None:
                return build_final_advice(state, pred, econ)
            return build_advice(state, pred, econ)
        except Exception as exc:  # advice must never break capture/recognition
            return {
                "error": str(exc),
                "venue": {"key": state.venue},
                "phase_banner": state.phase or "建议暂不可用",
                "players": [],
                "alerts": [f"建议引擎异常: {exc}"],
                "clue_buy": {"action": "wait", "reason": "建议引擎异常"},
                "clue_auction": {"action": "wait", "reason": "建议引擎异常"},
                "final_bid": {"action": "wait", "instruction": "建议引擎异常"},
            }

    @staticmethod
    def _is_final_phase(state: MatchState) -> bool:
        return state.phase in ("最终拍卖", "出价阶段") or state.round_num >= 5

    @staticmethod
    def _prediction_signature(state: MatchState) -> str:
        """Signature of the inputs that actually affect the simulation.

        Countdown, sunk cost and the bid panel are deliberately excluded so
        the expensive prediction can be reused while the board is unchanged.
        """
        board = [
            (
                item.r0,
                item.c0,
                item.r1,
                item.c1,
                item.has_outline,
                item.outline_kind,
                item.quality,
                item.category_id,
                item.is_full_info,
                item.exact_item_id,
            )
            for item in state.board_items
        ]
        payload = {
            "venue": state.venue,
            "round": state.round_num,
            "board": board,
            "clues": state.clues.model_dump(),
        }
        return json.dumps(payload, sort_keys=True, default=str)

    @staticmethod
    def _prediction_summary(pred: Optional[PredictionResult]) -> Optional[dict]:
        if pred is None:
            return None
        return {
            "expected_total": pred.expected_total,
            "p25": pred.p25,
            "p50": pred.p50,
            "p75": pred.p75,
            "recommended_bid_safe": pred.recommended_bid_safe,
            "recommended_bid_fair": pred.recommended_bid_fair,
        }

    @staticmethod
    def _advice_summary(state: MatchState, advice: dict) -> dict:
        clue_buy = advice.get("clue_buy") or {}
        clue_auction = advice.get("clue_auction") or {}
        final_bid = advice.get("final_bid") or {}
        if state.phase in ("最终拍卖", "出价阶段") or state.round_num >= 5:
            action = final_bid.get("action", "wait")
            instruction = final_bid.get("instruction", "")
            target_bid = final_bid.get("target_bid")
        elif state.phase in ("线索拍卖", "抢拍阶段"):
            action = clue_auction.get("action", "wait")
            instruction = clue_auction.get("reason", "")
            target_bid = clue_auction.get("max_wtp")
        elif state.phase == "线索购买":
            action = clue_buy.get("action", "wait")
            instruction = clue_buy.get("reason", "")
            target_bid = None
        else:
            action = advice.get("phase_banner", state.phase or "wait")
            instruction = ""
            target_bid = None
        return {
            "action": action,
            "instruction": instruction,
            "target_bid": target_bid,
            "sunk_cost": state.sunk_cost,
            "remaining_bids": final_bid.get("remaining_bids"),
        }

    def _track_trajectory(
        self,
        state: MatchState,
        pred: Optional[PredictionResult],
        advice: dict,
    ) -> None:
        relevant = (
            state.screen_type in ("matching_confirm", "debrief") or state.in_auction
        )
        new_match = relevant and not bool(self._match_id)
        if state.screen_type == "matching_confirm":
            self._saw_matching_confirm = True
            new_match = new_match or self._last_screen_type != "matching_confirm"
        elif state.in_auction and state.round_num >= 1:
            if self._last_screen_type == "debrief":
                new_match = True
            elif state.round_num == 1 and self._last_screen_type not in (
                "matching_confirm",
                "board",
                "clue_table",
                "clue_log",
                "final_auction",
            ):
                new_match = True
        if new_match:
            if (
                state.in_auction
                and state.round_num == 1
                and state.screen_type != "matching_confirm"
                and not self._saw_matching_confirm
            ):
                # A skipped confirmation screen must not leave last match's
                # avatars in this match's trajectory/settlement record.
                tracker = getattr(self, "tracker", None)
                if tracker is not None:
                    tracker.begin_new_match(keep_pending=True)
            if state.screen_type != "matching_confirm":
                self._saw_matching_confirm = False
            self._match_id = self._new_match_id()
            self._match_trajectory.clear()
            self._trajectory_signature = ""
            self._last_debrief_gt = None
            self._last_debrief_state = None
            self._final_prediction = None
            self._final_advice = None
            self._settlement_recorded = False
        if state.screen_type in ("matching_confirm", "debrief") or state.in_auction:
            board = [
                (
                    item.r0,
                    item.c0,
                    item.r1,
                    item.c1,
                    item.has_outline,
                    item.outline_kind,
                    item.quality,
                    item.category_id,
                    item.exact_item_id,
                )
                for item in state.board_items
            ]
            players = [
                (player.seat, player.character_slug, player.character_name)
                for player in state.players
            ]
            clue_buy = advice.get("clue_buy") or {}
            clue_auction = advice.get("clue_auction") or {}
            final_bid = advice.get("final_bid") or {}
            key_payload = {
                "screen": state.screen_type,
                "round": state.round_num,
                "phase": state.phase,
                "venue": state.venue,
                "board": board,
                "players": players,
                "actions": (
                    clue_buy.get("action"),
                    clue_auction.get("action"),
                    final_bid.get("action"),
                    final_bid.get("target_bid"),
                ),
            }
            signature = json.dumps(key_payload, sort_keys=True, default=str)
            if signature != self._trajectory_signature:
                outline_risk = advice.get("outline_risk")
                snapshot = {
                    "ts": round(time.time(), 3),
                    "round": state.round_num,
                    "phase": state.phase,
                    "venue": state.venue,
                    "players": [
                        {
                            "seat": player.seat,
                            "character_slug": player.character_slug,
                            "character_name": player.character_name,
                            "avatar_score": round(float(player.avatar_score), 3),
                            "match_source": player.match_source,
                            "top_candidates": [
                                {
                                    "slug": cand.slug,
                                    "name": cand.name,
                                    "score": round(float(cand.score), 3),
                                }
                                for cand in player.top_candidates[:3]
                            ],
                        }
                        for player in state.players
                    ],
                    "board_outline_snapshot": [
                        {
                            "r0": item.r0,
                            "c0": item.c0,
                            "r1": item.r1,
                            "c1": item.c1,
                            "has_outline": item.has_outline,
                            "outline_kind": item.outline_kind,
                            "quality": item.quality,
                            "category_id": item.category_id,
                            "exact_item_id": item.exact_item_id,
                            "outline_risk": outline_risk,
                        }
                        for item in state.board_items
                    ],
                    "prediction_summary": self._prediction_summary(pred),
                    "advice_summary": self._advice_summary(state, advice),
                }
                self._match_trajectory.append(snapshot)
                self._trajectory_signature = signature
        self._last_screen_type = state.screen_type
        self._last_round = state.round_num

    def _write_settlement(
        self,
        state: MatchState,
        pred: Optional[PredictionResult],
        advice: Optional[dict],
        fallback: bool,
    ) -> bool:
        if self._settlement_recorded or not self._match_id:
            return False
        gt = state.debrief or self._last_debrief_gt
        if gt is None:
            return False
        target_state = state
        if state.debrief is None:
            target_state = state.model_copy(update={"debrief": gt})
        record_pred = self._final_prediction or pred
        # Once the debrief is in hand, rebuild the advice from the settled
        # state: the row must record what the HUD says at settlement, not the
        # stale raise/hold instruction captured during the final auction.
        if state.debrief is not None:
            record_advice = self._build_advice(state, record_pred)
        else:
            record_advice = self._final_advice or advice
        row = build_settlement_record(
            target_state,
            record_pred,
            record_advice,
            self._match_trajectory,
            self._match_id,
            run_id=self._run_id,
            fallback=fallback,
        )
        if record_settlement(None, row):
            self._settlement_recorded = True
            self._pending_settlement_row = None
            LOG_BUFFER.append("SETTLE", f"已写入战报 (match_id={self._match_id})")
            return True
        cfg = load_config()
        if cfg.get("save_settlements", False) and record_settlement(
            default_settlement_path(), row
        ):
            self._settlement_recorded = True
            self._pending_settlement_row = None
            LOG_BUFFER.append(
                "SETTLE",
                f"已写入战报 {default_settlement_path().name} (match_id={self._match_id})",
            )
            return True
        self._pending_settlement_row = row
        return False

    def _predict(self, state: MatchState) -> PredictionResult:
        """本地离线预测（不加载任何远程先验或校准包）。"""
        return self.predictor.predict(state, n_sim=1000)

    def _retry_pending_settlement(self) -> None:
        row = self._pending_settlement_row
        if row is None or self._settlement_recorded:
            return
        if record_settlement(None, row):
            self._settlement_recorded = True
            self._pending_settlement_row = None

    def _publish_snapshot(
        self,
        state: MatchState,
        pred: Optional[PredictionResult],
        advice: Optional[dict] = None,
        fast_final: bool = False,
    ) -> None:
        st_dict = state.model_dump()
        pr_dict = pred.model_dump() if pred else None
        if advice is None:
            advice = self._build_advice(state, pred, fast_final)

        # A debrief that is left before its animation stabilises still deserves
        # one fallback row.  Do this before a new matching screen clears the
        # previous match's trajectory.
        self._retry_pending_settlement()
        if (
            self._last_screen_type == "debrief"
            and state.screen_type != "debrief"
            and not self._settlement_recorded
        ):
            fallback_state = self._last_debrief_state or state
            self._write_settlement(
                fallback_state,
                self._final_prediction or pred,
                self._final_advice or advice,
                fallback=True,
            )

        self._track_trajectory(state, pred, advice)

        if state.in_auction and self._is_final_phase(state) and pred is not None:
            self._final_prediction = pred
            self._final_advice = advice
        if state.screen_type == "debrief" and state.debrief is not None:
            self._last_debrief_gt = state.debrief
            self._last_debrief_state = state.model_copy(deep=True)
            if state.debrief.is_complete and not self._settlement_recorded:
                self._write_settlement(state, pred, advice, fallback=False)

        with self._snapshot_lock:
            self._state_snapshot = st_dict
            self._pred_snapshot = pr_dict
            self._advice_snapshot = advice
            self.last_prediction = pred

    def _sync_catalog_venue(self, state: MatchState) -> None:
        if state.venue in VENUE_PROFILES and state.venue != self.catalog.venue:
            self.catalog.set_venue(state.venue)

    def _record_timing(self, sample: dict) -> None:
        self._timing_samples.append(sample)
        if len(self._timing_samples) > 120:
            del self._timing_samples[:-120]
        flag = str(os.environ.get("ZZZ_PLAYTEST_MODE", "")).strip().lower()
        if flag not in {"1", "true", "on", "yes"}:
            return
        now = time.time()
        if now - self._last_timing_print < 5.0:
            return
        self._last_timing_print = now
        recent = self._timing_samples[-30:]

        def pct(key: str, q: float) -> float:
            values = sorted(float(s.get(key) or 0.0) for s in recent)
            if not values:
                return 0.0
            return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]

        last = recent[-1]
        print(
            "[timing] n={n} age={age:.0f}ms capture={cap:.0f}ms "
            "update={up:.0f}/{up95:.0f}ms predict={pr:.0f}ms advice={ad:.0f}ms "
            "total={tot:.0f}/{tot95:.0f}ms det={det} nodet={nodet} dropped={drop} "
            "screen={screen} R{round} {phase}".format(
                n=len(recent),
                age=last.get("frame_age_ms", 0.0),
                cap=last.get("capture_ms", 0.0),
                up=pct("update_ms", 0.5),
                up95=pct("update_ms", 0.95),
                pr=pct("predict_ms", 0.5),
                ad=pct("advice_ms", 0.5),
                tot=pct("total_ms", 0.5),
                tot95=pct("total_ms", 0.95),
                det=last.get("det_calls", 0),
                nodet=last.get("nodet_calls", 0),
                drop=last.get("dropped_frames", 0),
                screen=last.get("screen", "?"),
                round=last.get("round", 0),
                phase=last.get("phase", "") or "-",
            ),
            flush=True,
        )

    def _match_warning_is_new(self, warning: str) -> bool:
        """Return True once per match for a repeated status warning."""
        key = str(warning or "").strip()
        if not key or key in self._match_warning_keys:
            return False
        self._match_warning_keys.add(key)
        return True

    def _stabilize_prediction(
        self, state: MatchState, prediction: Optional[PredictionResult]
    ) -> tuple[Optional[PredictionResult], bool]:
        """Hold one frame when an estimate collapses like an occluded frame.

        The game can briefly cover the board or the reference-price header
        during transitions while the tracker still reports ``in_auction``.
        Those frames used to publish a 2-4x lower E[V] for a single capture.
        Keep the previous result for the first such frame; accept the new
        result if the collapse repeats on the next capture.
        """
        if prediction is None or not state.in_auction:
            return prediction, False

        context = (state.venue or "", int(state.round_num or 0))
        if context != self._prediction_context:
            self._prediction_context = context
            self._prediction_hold_streak = 0
            self._prediction_hold_logged = False
            self._parse_low_streak = 0
            self._parse_low_logged = False
            return prediction, False

        previous = self.last_prediction
        if state.parse_confidence == "low":
            # A low-confidence parse must not poison the live estimate with a
            # single bad frame. Hold the previous result for one capture, then
            # accept the repeated verdict so a genuinely degraded board can
            # still move the estimate.
            self._parse_low_streak += 1
            if previous is not None and self._parse_low_streak < 2:
                if not self._parse_low_logged:
                    self._parse_low_logged = True
                    LOG_BUFFER.append(
                        "PREDICT",
                        "解析置信度低（盘面/线索冲突），暂不更新估值粒子；"
                        f"保持上一帧 E[V]={previous.expected_total:,.0f}",
                    )
                return previous, True
            if self._parse_low_streak == 2:
                LOG_BUFFER.append(
                    "PREDICT",
                    "解析置信度连续偏低，已采用新结果但建议人工核对盘面",
                )
            return prediction, False
        if self._parse_low_streak:
            LOG_BUFFER.append("PREDICT", "解析置信度恢复，继续使用本帧结果")
        self._parse_low_streak = 0
        self._parse_low_logged = False

        if is_transient_prediction_drop(previous, prediction):
            self._prediction_hold_streak += 1
            if self._prediction_hold_streak < 2:
                if not self._prediction_hold_logged:
                    self._prediction_hold_logged = True
                    LOG_BUFFER.append(
                        "PREDICT",
                        "估值单帧骤降且后验退化为单点，疑似过渡遮挡/参考价误识别；"
                        f"暂保持上一帧 E[V]={previous.expected_total:,.0f}",
                    )
                return previous, True
            LOG_BUFFER.append(
                "PREDICT",
                "估值连续两帧偏低，已采用新结果（可能确有新线索）",
            )
            self._prediction_hold_streak = 0
            self._prediction_hold_logged = False
            return prediction, False

        if self._prediction_hold_streak:
            LOG_BUFFER.append("PREDICT", "估值已恢复，继续使用本帧结果")
        self._prediction_hold_streak = 0
        self._prediction_hold_logged = False
        return prediction, False

    def _on_frame(self, frame_bgr) -> None:
        with self._compute_lock:
            frame_started = time.perf_counter()
            if hasattr(self.parser, "begin_frame"):
                self.parser.begin_frame()
            t0 = frame_started
            state = self.tracker.update(frame_bgr)
            self._last_update_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self._sync_catalog_venue(state)
            signature = self._prediction_signature(state)
            fast_final = self._is_final_phase(state)
            pred = self.last_prediction
            if state.in_auction and (pred is None or signature != self._pred_signature):
                t0 = time.perf_counter()
                fresh = self._predict(state)
                self.last_predict_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                pred, held = self._stabilize_prediction(state, fresh)
                if held:
                    # Re-run next frame so a real two-frame collapse can be
                    # confirmed instead of freezing the held result forever.
                    self._pred_signature = None
                else:
                    self._pred_signature = signature
                if pred is not None and not held:
                    LOG_BUFFER.append(
                        "PREDICT",
                        f"E[V]={pred.expected_total:,.0f} · P25~P75={pred.p25 / 10000:.0f}万~{pred.p75 / 10000:.0f}万 · 耗时 {self.last_predict_ms:.1f}ms",
                    )
            new_match = (
                state.screen_type == "matching_confirm"
                and self._last_screen_type != "matching_confirm"
            ) or (
                state.in_auction
                and state.round_num == 1
                and self._last_screen_type in ("", "idle", "debrief")
            )
            if new_match:
                self._match_warning_keys.clear()
            t0 = time.perf_counter()
            advice = self._build_advice(state, pred, fast_final)
            self._last_advice_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self._last_fast_final = fast_final
            prev_key = (self._last_screen_type, self._last_round)
            cur_key = (state.screen_type, state.round_num)
            if cur_key != prev_key and state.screen_type != "idle":
                roster = " / ".join(
                    f"{p.seat}P {p.character_name or '未知'}" for p in state.players
                )
                LOG_BUFFER.append(
                    "MATCH",
                    f"{state.venue or '未知场馆'} · R{state.round_num} {state.phase or state.screen_type}"
                    + (f" · {roster}" if roster else ""),
                )
            for warn in (advice or {}).get("alerts", [])[:1]:
                if cur_key != prev_key and self._match_warning_is_new(str(warn)):
                    LOG_BUFFER.append("WARN", str(warn), level="WARNING")
            self._publish_snapshot(state, pred, advice, fast_final)
            self._last_capture_ms = float(self.worker.last_capture_ms)
            self._last_frame_age_ms = float(self.worker.last_frame_age_ms)
            self._last_total_ms = round(
                (time.perf_counter() - frame_started) * 1000.0, 1
            )
            self._last_ocr_stats = (
                self.parser.frame_stats() if hasattr(self.parser, "frame_stats") else {}
            )
            self._record_timing(
                {
                    "frame_age_ms": self._last_frame_age_ms,
                    "capture_ms": self._last_capture_ms,
                    "update_ms": self._last_update_ms,
                    "predict_ms": self.last_predict_ms,
                    "advice_ms": self._last_advice_ms,
                    "total_ms": self._last_total_ms,
                    "det_calls": self._last_ocr_stats.get("det_calls", 0),
                    "nodet_calls": self._last_ocr_stats.get("nodet_calls", 0),
                    "ocr_ms": self._last_ocr_stats.get("ocr_ms", 0.0),
                    "dropped_frames": self.worker.dropped_frames,
                    "screen": state.screen_type,
                    "round": state.round_num,
                    "phase": state.phase,
                }
            )

    def recompute(self) -> Optional[PredictionResult]:
        with self._compute_lock:
            self._sync_catalog_venue(self.tracker.state)
            t0 = time.perf_counter()
            pred = self._predict(self.tracker.state)
            self.last_predict_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self._pred_signature = self._prediction_signature(self.tracker.state)
            fast_final = self._is_final_phase(self.tracker.state)
            t0 = time.perf_counter()
            advice = self._build_advice(self.tracker.state, pred, fast_final)
            self._last_advice_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self._last_fast_final = fast_final
            self._publish_snapshot(self.tracker.state, pred, advice, fast_final)
            return pred

    def reset(self) -> None:
        with self._compute_lock:
            self.tracker.reset()
            self._init_tracking_state()
            self._pred_signature = None
            self._last_update_ms = 0.0
            self._last_advice_ms = 0.0
            self._last_fast_final = False
            self._parse_low_streak = 0
            self._parse_low_logged = False
            self._publish_snapshot(self.tracker.state, None)


engine = AppEngine()


class StartCaptureReq(BaseModel):
    monitor_index: int = 1
    interval_sec: float = 0.9


class VenueReq(BaseModel):
    venue: str


class PlayerOverrideReq(BaseModel):
    seat: int
    character_slug: str


def _can_override_players(state: MatchState) -> bool:
    return state.screen_type == "matching_confirm" or (
        state.in_auction and 0 < state.round_num <= 1
    )


@app.post("/api/players/override")
def override_player(req: PlayerOverrideReq):
    if not 1 <= req.seat <= 4:
        raise HTTPException(status_code=400, detail="席位必须在 1~4 之间")
    profile = engine.characters.get(req.character_slug)
    if profile is None:
        raise HTTPException(status_code=400, detail="未知角色")
    if not _can_override_players(engine.tracker.state):
        raise HTTPException(status_code=409, detail="第 2 回合起角色已锁定")
    engine.tracker.set_manual_player(
        req.seat,
        slug=profile.slug,
        name=profile.name,
        threat_level=profile.threat_level,
        archetype=profile.archetype,
    )
    engine._pred_signature = None
    engine.recompute()
    return get_state()


@app.post("/api/venue")
def set_venue(req: VenueReq):
    if req.venue not in VENUE_PROFILES:
        raise HTTPException(status_code=400, detail="无效场次")
    with engine._compute_lock:
        engine.catalog.set_venue(req.venue)
        if engine.tracker.state.venue != req.venue:
            engine._pred_signature = None
        engine.tracker.state.venue = req.venue
        in_auction = engine.tracker.state.in_auction
        if not in_auction:
            engine._publish_snapshot(engine.tracker.state, engine.last_prediction)
    if in_auction:
        engine.recompute()
    return get_state()


class ManualClueReq(BaseModel):
    kind: str  # "quality" | "category" | "cell_size" | "total_items"
    key: Optional[str] = (
        None  # "C"/"B"/"A"/"S"/"Z" or category_id "1".."6" or cell_size "1".."12"
    )
    count: Optional[int] = None
    total_cells: Optional[int] = None
    total_value: Optional[int] = None
    avg_value: Optional[float] = None


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/hud")
def hud():
    """悬浮 HUD 专用的精简页面（也可直接在浏览器里打开）。"""
    return FileResponse(str(STATIC_DIR / "hud.html"))


@app.get("/api/character-avatar/{slug}")
def character_avatar(slug: str):
    profile = engine.characters.get(slug)
    if profile is None:
        raise HTTPException(status_code=404, detail="未知角色")
    path = profile.avatar_path
    if not path.is_file():
        raise HTTPException(status_code=404, detail="头像文件缺失")
    return FileResponse(str(path), media_type="image/png")


class HudConfigReq(BaseModel):
    hotkeys: Optional[dict] = None
    opacity: Optional[int] = None


@app.get("/api/hud/config")
def get_hud_config():
    from .overlay import get_active_controller, is_running

    cfg = load_config()
    ctrl = get_active_controller()
    return {
        "config": cfg,
        "hotkeys": hotkey_items(cfg),
        "status": ctrl.hotkey_status() if ctrl else {},
        "active": is_running(),
    }


@app.post("/api/hud/config")
def update_hud_config(req: HudConfigReq):
    from .overlay import get_active_controller
    from .winutil import format_hotkey, parse_hotkey

    cfg = load_config()
    if req.opacity is not None:
        cfg["opacity"] = max(15, min(100, int(req.opacity)))
    if req.hotkeys:
        merged = dict(cfg.get("hotkeys", {}))
        for name, spec in req.hotkeys.items():
            if name not in merged:
                continue
            if spec in (None, ""):
                # 留空会导致「穿透」开启后无法用热键关掉，直接拒绝
                raise HTTPException(status_code=400, detail=f"「{name}」不能为空")
            if parse_hotkey(spec) is None:
                raise HTTPException(status_code=400, detail=f"热键格式无效: {spec}")
            merged[name] = spec
        # 同一组合键不能绑两个动作，否则后注册的那个必然失败
        seen = {}
        for name, spec in merged.items():
            key = parse_hotkey(spec)
            if key is None:
                continue
            if key in seen:
                raise HTTPException(
                    status_code=400,
                    detail=f"{format_hotkey(*key)} 被重复绑定到「{seen[key]}」和「{name}」",
                )
            seen[key] = name
        cfg["hotkeys"] = merged

    cfg = save_config(cfg)
    ctrl = get_active_controller()
    status = ctrl.reload_hotkeys(cfg) if ctrl else {}
    return {
        "config": cfg,
        "hotkeys": hotkey_items(cfg),
        "status": status,
        "active": bool(ctrl is not None and ctrl.hwnd),
    }


@app.post("/api/hud/reset-position")
def reset_hud_position():
    from .overlay import get_active_controller

    ctrl = get_active_controller()
    if ctrl is None or not ctrl.hwnd:
        raise HTTPException(status_code=409, detail="悬浮 HUD 未启动")
    ctrl.reset_position()
    return {"ok": True, "config": load_config()}


@app.post("/api/hud/probe")
def probe_hud_hotkey(req: HudConfigReq):
    """保存前先探一下组合键有没有被别的程序占用。"""
    from .winutil import parse_hotkey, probe_hotkey

    result = {}
    for name, spec in (req.hotkeys or {}).items():
        parsed = parse_hotkey(spec)
        result[name] = None if parsed is None else probe_hotkey(*parsed)
    return {"available": result}


@app.get("/api/monitors")
def get_monitors():
    return {"monitors": list_monitors()}


@app.post("/api/capture/start")
def start_capture(req: StartCaptureReq):
    try:
        engine.worker.start(
            monitor_index=req.monitor_index, interval_sec=req.interval_sec
        )
    except Exception as exc:
        LOG_BUFFER.append(
            "CAPTURE", f"启动屏幕捕获失败: {type(exc).__name__}: {exc}", level="ERROR"
        )
        raise HTTPException(status_code=500, detail=f"启动屏幕捕获失败: {exc}") from exc
    running = engine.worker.running
    LOG_BUFFER.append(
        "CAPTURE",
        f"开始持续捕获：显示器 {engine.worker.monitor_index} · 间隔 {engine.worker.interval_sec:.1f}s"
        + (
            ""
            if running
            else f" · 线程未存活{(' · ' + engine.worker.last_error) if engine.worker.last_error else ''}"
        ),
        level="INFO" if running else "ERROR",
    )
    return {"ok": running, "running": running}


@app.post("/api/capture/stop")
def stop_capture():
    was_running = engine.worker.running
    engine.worker.stop()
    LOG_BUFFER.append(
        "CAPTURE",
        "已请求停止屏幕捕获" if was_running else "停止请求：屏幕捕获未在运行",
    )
    return {"ok": True, "running": engine.worker.running}


@app.post("/api/capture/once")
def capture_once(req: StartCaptureReq):
    engine.worker.monitor_index = req.monitor_index
    frame = engine.worker.capture_once()
    if frame is None:
        LOG_BUFFER.append(
            "CAPTURE",
            f"单帧捕获失败：显示器 {req.monitor_index} 未返回画面",
            level="ERROR",
        )
        raise HTTPException(status_code=500, detail="截屏失败")
    LOG_BUFFER.append(
        "CAPTURE",
        f"单帧捕获成功：显示器 {req.monitor_index} · {frame.shape[1]}×{frame.shape[0]}",
    )
    engine._on_frame(frame)
    return get_state()


@app.post("/api/reset")
def reset_match():
    engine.reset()
    return {"ok": True}


@app.post("/api/clue")
def add_manual_clue(req: ManualClueReq):
    with engine._compute_lock:
        clues = engine.tracker.state.clues
        if req.kind == "total_items" and req.count is not None:
            clues.total_items = req.count
        elif req.kind == "highest_quality":
            if req.key is None or req.key == "":
                clues.highest_quality = None
            else:
                q = LABEL_TO_QUALITY.get(req.key.upper())
                if q is None:
                    raise HTTPException(status_code=400, detail="无效品质")
                clues.highest_quality = q
        elif req.kind == "quality" and req.key:
            q = LABEL_TO_QUALITY.get(req.key.upper())
            if q is None:
                raise HTTPException(status_code=400, detail="无效品质")
            st = clues.by_quality.setdefault(q, StatRow())
            if req.count is not None:
                st.count = req.count
            if req.total_cells is not None:
                st.total_cells = req.total_cells
            if req.total_value is not None:
                st.total_value = req.total_value
                st.total_value_tolerance = 0
            if req.avg_value is not None:
                st.avg_value = req.avg_value
                st.avg_value_tolerance = 1
        elif req.kind == "category" and req.key:
            cid = int(req.key)
            st = clues.by_category.setdefault(cid, StatRow())
            if req.count is not None:
                st.count = req.count
            if req.total_cells is not None:
                st.total_cells = req.total_cells
            if req.total_value is not None:
                st.total_value = req.total_value
                st.total_value_tolerance = 0
            if req.avg_value is not None:
                st.avg_value = req.avg_value
                st.avg_value_tolerance = 1
        elif req.kind == "cell_size" and req.key:
            sz = int(req.key)
            st = clues.by_cell_size.setdefault(sz, StatRow())
            if req.avg_value is not None:
                st.avg_value = req.avg_value
                st.avg_value_tolerance = 1
            if req.count is not None:
                st.count = req.count
            # 占格数分组也带总格数/总价值，手动补充时一并落库
            if req.total_cells is not None:
                st.total_cells = req.total_cells
            if req.total_value is not None:
                st.total_value = req.total_value
                st.total_value_tolerance = 0
        engine.tracker.state.in_auction = True
    engine.recompute()
    return get_state()


@app.get("/api/state")
def get_state():
    with engine._snapshot_lock:
        st_dict = engine._state_snapshot
        pr_dict = engine._pred_snapshot
        advice = engine._advice_snapshot
    jev_packet = None
    try:
        jev_packet = engine.tracker.state.to_jev_packet().model_dump()
    except Exception:
        jev_packet = None
    return {
        "capture": {
            "running": engine.worker.running,
            "monitor_index": engine.worker.monitor_index,
            "interval_sec": engine.worker.interval_sec,
            "frame_count": engine.worker.frame_count,
            "processed_frames": engine.worker.processed_frames,
            "dropped_frames": engine.worker.dropped_frames,
            "last_capture_ms": engine.worker.last_capture_ms,
            "last_frame_age_ms": engine.worker.last_frame_age_ms,
            "last_update_ms": engine._last_update_ms,
            "last_predict_ms": engine.last_predict_ms,
            "last_final_parse_ms": engine.tracker.last_final_parse_ms,
            "last_advice_ms": engine._last_advice_ms,
            "last_total_ms": engine._last_total_ms,
            "last_ocr": engine._last_ocr_stats,
            "fast_final": engine._last_fast_final,
            "last_error": engine.worker.last_error,
        },
        "state": st_dict,
        "prediction": pr_dict,
        "advice": advice,
        "jev_packet": jev_packet,
        "can_override_players": bool(
            st_dict.get("screen_type") == "matching_confirm"
            or (
                st_dict.get("in_auction")
                and 0 < int(st_dict.get("round_num") or 0) <= 1
            )
        ),
        "meta": {
            "quality_labels": QUALITY_LABELS,
            "category_names": CATEGORY_NAMES,
            "sprites_loaded": len(engine.parser.sprites),
            "venue": engine.catalog.venue,
            "venues": [{"id": k, "name": v["name"]} for k, v in VENUE_PROFILES.items()],
            "characters": [
                {
                    "slug": p.slug,
                    "name": p.name,
                    "short_name": p.short_name,
                    "threat_level": p.threat_level,
                    "archetype": p.archetype,
                    "snipe_risk": p.snipe_risk,
                    "threat_by_round": p.threat_by_round,
                    "avatar_url": f"/api/character-avatar/{p.slug}",
                    "trigger_rounds": p.trigger_rounds,
                }
                for p in sorted(engine.characters.values(), key=lambda x: x.id)
            ],
        },
    }
