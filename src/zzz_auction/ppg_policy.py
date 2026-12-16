"""Shadow PPG v4 final-auction ONNX inference engine (CPU-only, read-only).

Runs ``zzz_ppg_policy_v4_best.onnx`` (582.7 KB, ~0.04 ms/step on CPU) in
parallel Shadow mode alongside ``policy.plan_final_bid`` without overriding the
primary recommendation or touching ``data/models/jev_student_int8.onnx``.

Everything degrades gracefully: if ``onnxruntime`` or the model file is absent,
``available`` stays ``False`` and ``predict_final_bid_shadow()`` returns
``None``.
"""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from .models import FinalBidState, MatchState, PredictionResult
from .policy import VenueEconomics

MODEL_RELATIVE_PATH = Path("data") / "models" / "zzz_ppg_policy_v4_best.onnx"
MODEL_ENV_OVERRIDE = "ZZZ_PPG_MODEL_PATH"
SHADOW_ENABLE_ENV = "ZZZ_PPG_SHADOW_ENABLED"

LOW_FLOOR_GUARD_RATIO = 0.05
LOW_FLOOR_OVERESTIMATE_MULT = 3.0
DEBIAS_WARN_THRESHOLD = 0.25

_VENUE_CONFIG: Dict[str, Tuple[int, float, float, float, float, float]] = {
    # venue: (id, entry, cap, min_bid, step_small, step_large)
    "dazhong": (0, 0.0, 300_000.0, 50_000.0, 50_000.0, 200_000.0),
    "xingui": (1, 50_000.0, 4_000_000.0, 250_000.0, 250_000.0, 1_000_000.0),
    "fuhao": (2, 100_000.0, 8_000_000.0, 600_000.0, 500_000.0, 2_000_000.0),
}


def _softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    shifted = arr - float(np.max(arr))
    exp = np.exp(shifted)
    total = float(np.sum(exp))
    if not np.isfinite(total) or total <= 0.0:
        return np.zeros(arr.size, dtype=np.float64)
    return exp / total


def resolve_ppg_model_path(model_path: Optional[Path] = None) -> Path:
    if model_path is not None:
        return Path(model_path).expanduser()
    env_path = os.environ.get(MODEL_ENV_OVERRIDE)
    if env_path:
        return Path(env_path).expanduser()

    candidates = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / MODEL_RELATIVE_PATH)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / MODEL_RELATIVE_PATH)
    candidates.append(Path(__file__).resolve().parents[2] / MODEL_RELATIVE_PATH)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[-1]


@dataclass(frozen=True)
class PpgFinalAdvice:
    action: str
    action_index: int
    target_bid: int
    increment: int
    confidence: float
    action_probs: Tuple[float, ...]
    s2_debias_ratio: float
    s2_debias_amount: float
    s2_warning: str
    opp_wtp_estimates: Tuple[float, float, float]
    guard_triggered: bool
    note: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "action_index": self.action_index,
            "target_bid": self.target_bid,
            "increment": self.increment,
            "confidence": round(self.confidence, 4),
            "action_probs": [round(p, 4) for p in self.action_probs],
            "s2_debias_ratio": round(self.s2_debias_ratio, 4),
            "s2_debias_amount": round(self.s2_debias_amount, 0),
            "s2_warning": self.s2_warning,
            "opp_wtp_estimates": [round(x, 0) for x in self.opp_wtp_estimates],
            "guard_triggered": self.guard_triggered,
            "note": self.note,
        }


def build_final_obs_v4(
    state: MatchState,
    prediction: PredictionResult,
    economics: VenueEconomics,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, ...], float, float, float]:
    """Encode (MatchState, PredictionResult, VenueEconomics) to v4 33-dim obs."""
    venue_key = str(state.venue or "fuhao").lower()
    vid, default_entry, cap, default_min_b, default_step_s, default_step_l = (
        _VENUE_CONFIG.get(venue_key, _VENUE_CONFIG["fuhao"])
    )
    entry = float(economics.entry_fee or default_entry)
    min_b = float(economics.final_min_bid or default_min_b)
    bid_steps = sorted(int(s) for s in (economics.bid_steps or ()) if int(s) > 0)
    step_s = float(bid_steps[0]) if bid_steps else default_step_s
    step_l = float(bid_steps[-1]) if len(bid_steps) >= 2 else default_step_l
    steps = (0.0, step_s, 2.0 * step_s, step_l, 2.0 * step_l)

    panel = state.final_bid_state or FinalBidState()
    ev = float(prediction.expected_total or 0.0)
    kmin = float(prediction.known_min or 0.0)
    kmax = float(prediction.known_max or max(ev * 1.5, kmin))
    kmin_ratio = min(1.0, max(0.0, kmin / max(ev, 1.0)))
    unc = min(2.0, max(0.0, (kmax - kmin) / max(ev, 1.0)))

    sunk = float(state.sunk_cost or 0.0)
    balance_raw = getattr(state, "player_balance", None)
    if balance_raw is None:
        balance_raw = getattr(state, "balance", None)
    balance = (
        float(balance_raw) if balance_raw is not None and balance_raw > 0 else cap * 1.5
    )
    bids_left = max(
        0, min(5, int(panel.remaining_bids if panel.remaining_bids is not None else 5))
    )
    my_bid = float(panel.my_bid or 0.0)
    rank_bids = [int(r.bid or 0) for r in (panel.rankings or ()) if int(r.bid or 0) > 0]
    if panel.rank_bid_values:
        rank_bids.extend(int(v) for v in panel.rank_bid_values if int(v) > 0)
    cur_high = float(max(rank_bids, default=0))
    cur_high = max(cur_high, my_bid)
    is_leader = (
        1.0
        if (
            not panel.must_raise
            and (bool(panel.is_leading) or (cur_high > 0 and my_bid >= cur_high))
        )
        else 0.0
    )
    has_bid = 1.0 if my_bid > 0 else 0.0
    next_min = max(min_b, cur_high + step_s) if cur_high > 0 else min_b
    step_idx = max(0, min(5, 5 - bids_left))

    self_f = [
        min(4.0, ev / cap),
        min(2.0, kmin / cap),
        min(5.0, kmax / cap),
        kmin_ratio,
        unc,
        min(3.0, balance / cap),
        min(1.0, (sunk + entry) / cap),
        bids_left / 5.0,
        min(3.0, cur_high / cap),
        min(3.0, cur_high / max(ev, 1.0)),
        min(3.0, next_min / max(ev, 1.0)),
        is_leader,
        has_bid,
        step_idx / 8.0,
        1.0,
    ]
    venue_oh = [1.0 if vid == j else 0.0 for j in range(3)]

    beh_map: Dict[int, Mapping[str, Any]] = {}
    behavior_rows = getattr(state, "behavior", None) or getattr(
        state, "players_behavior", ()
    )
    for row in behavior_rows or ():
        row_d = (
            row.model_dump()
            if hasattr(row, "model_dump")
            else (dict(row) if isinstance(row, Mapping) else {})
        )
        seat_num = int(row_d.get("seat") or 0)
        if seat_num in (2, 3, 4):
            beh_map[seat_num] = row_d

    seat_final_bids: Dict[int, float] = {}
    for r in panel.rankings or ():
        if not r.is_self and int(r.bid or 0) > 0:
            p_str = str(r.player or "")
            for s in (2, 3, 4):
                if f"{s}P" in p_str.upper():
                    seat_final_bids[s] = max(seat_final_bids.get(s, 0.0), float(r.bid))

    opp_f = []
    for idx, seat in enumerate((2, 3, 4)):
        b = beh_map.get(seat)
        if b:
            auc_wins = min(1.0, float(b.get("clues_won") or 0) / 6.0)
            high_star = min(1.0, float(b.get("known_clue_count") or 0) / 4.0)
            spend = min(3.0, float(b.get("spent_est") or 0) / cap)
            sniped = 1.0 if (b.get("sniped_rounds") or []) else 0.0
            fbid = min(
                3.0, seat_final_bids.get(seat, cur_high if idx == 0 else 0.0) / cap
            )
        else:
            auc_wins = 0.3 if idx == 0 else 0.2
            high_star = 0.25 if idx == 0 else 0.15
            spend = 0.2 if idx == 0 else 0.1
            sniped = 0.0
            fbid = min(3.0, cur_high / cap) if idx == 0 else 0.0
        opp_f.extend([auc_wins, high_star, spend, sniped, fbid])

    obs = np.array([self_f + venue_oh + opp_f], dtype=np.float32)

    can_bid = (is_leader < 0.5) and (bids_left > 0)
    base_bid = cur_high if cur_high > 0 else max(0.0, min_b - step_s)
    mask_row = [True]
    for s in steps[1:]:
        cand = base_bid + s
        ok = can_bid and (cand <= balance) and (kmax <= 0 or cand <= kmax * 1.05)
        mask_row.append(bool(ok))
    action_mask = np.array([mask_row], dtype=bool)
    return obs, action_mask, steps, cap, cur_high, min_b


class PpgFinalPolicyEngine:
    """Thread-safe CPU ONNX runner for ``zzz_ppg_policy_v4_best.onnx``."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = resolve_ppg_model_path(model_path)
        self._lock = threading.Lock()
        self._session: Any = None
        self._error: Optional[str] = None
        self._load()

    def _load(self) -> None:
        if not self.model_path.is_file():
            self._error = f"PPG model not found: {self.model_path}"
            return
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._error = None
        except Exception as exc:  # pragma: no cover - optional runtime
            self._session = None
            self._error = str(exc)

    @property
    def available(self) -> bool:
        return self._session is not None

    @property
    def error(self) -> Optional[str]:
        return self._error

    def infer(
        self,
        state: MatchState,
        prediction: PredictionResult,
        economics: VenueEconomics,
    ) -> Optional[PpgFinalAdvice]:
        if not self.available:
            return None
        ev = float(prediction.expected_total or 0.0)
        if ev <= 0:
            return None

        obs, action_mask, steps, cap, cur_high, min_b = build_final_obs_v4(
            state, prediction, economics
        )
        with self._lock:
            if self._session is None:
                return None
            logits, belief = self._session.run(
                None, {"obs": obs, "action_mask": action_mask}
            )

        masked_logits = np.asarray(logits[0], dtype=np.float64).reshape(-1).copy()
        mask_row = np.asarray(action_mask[0], dtype=bool).reshape(-1)
        if mask_row.shape == masked_logits.shape:
            masked_logits[~mask_row] = -1e9
        probs = _softmax(masked_logits)
        act_idx = int(np.argmax(masked_logits))
        kmin_ratio = float(obs[0, 3])
        kmin = float(prediction.known_min or 0.0)
        guard_triggered = False
        anchor = max(cur_high, min_b)
        if (
            act_idx > 0
            and kmin > 0
            and anchor > 0
            and kmin_ratio < LOW_FLOOR_GUARD_RATIO
            and ev > LOW_FLOOR_OVERESTIMATE_MULT * anchor
        ):
            act_idx = 0
            guard_triggered = True

        b_vec = belief[0]
        debias_ratio = float(b_vec[0]) if b_vec.size >= 1 else 0.0
        debias_amt = debias_ratio * cap
        opp_wtps = tuple(
            float(b_vec[i]) * cap if b_vec.size > i else 0.0 for i in (1, 2, 3)
        )
        if debias_ratio <= -DEBIAS_WARN_THRESHOLD:
            s2_warning = "overestimate"
        elif debias_ratio >= DEBIAS_WARN_THRESHOLD:
            s2_warning = "underestimate"
        else:
            s2_warning = ""

        is_leader = bool(obs[0, 11] >= 0.5)
        if is_leader:
            action = "hold"
            target_bid = int(round(cur_high))
            increment = 0
        elif act_idx == 0:
            action = "abandon"
            target_bid = int(
                round(float((state.final_bid_state or FinalBidState()).my_bid or 0))
            )
            increment = 0
        else:
            action = "raise"
            base_bid = cur_high if cur_high > 0 else max(0.0, min_b - steps[1])
            target_bid = int(round(base_bid + steps[act_idx]))
            increment = int(round(steps[act_idx]))

        conf = float(probs[act_idx]) if act_idx < probs.size else 0.0
        act_text = (
            "保持领先"
            if action == "hold"
            else (
                "弃权吃分红" if action == "abandon" else f"加价+{increment // 10000}万"
            )
        )
        warn_text = ""
        if guard_triggered:
            warn_text = " · 低保底护栏禁拍"
        elif s2_warning == "overestimate":
            warn_text = f" · S2疑高估约{abs(debias_amt) / 10000:.0f}万"
        elif s2_warning == "underestimate":
            warn_text = f" · S2疑低估约{abs(debias_amt) / 10000:.0f}万"
        note = f"PPG影子: {act_text} ({conf:.0%}){warn_text}"

        return PpgFinalAdvice(
            action=action,
            action_index=act_idx,
            target_bid=target_bid,
            increment=increment,
            confidence=conf,
            action_probs=tuple(float(p) for p in probs),
            s2_debias_ratio=debias_ratio,
            s2_debias_amount=debias_amt,
            s2_warning=s2_warning,
            opp_wtp_estimates=(opp_wtps[0], opp_wtps[1], opp_wtps[2]),
            guard_triggered=guard_triggered,
            note=note,
        )


_ENGINE_LOCK = threading.Lock()
_ENGINE: Optional[PpgFinalPolicyEngine] = None


def get_ppg_engine(force_reload: bool = False) -> PpgFinalPolicyEngine:
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None or force_reload:
            _ENGINE = PpgFinalPolicyEngine()
        return _ENGINE


def reset_ppg_engine() -> None:
    global _ENGINE
    with _ENGINE_LOCK:
        _ENGINE = None


def predict_final_bid_shadow(
    state: MatchState,
    prediction: PredictionResult,
    economics: VenueEconomics,
) -> Optional[Dict[str, Any]]:
    """Run Shadow PPG v4 inference if enabled and model is available."""
    raw_flag = str(os.environ.get(SHADOW_ENABLE_ENV, "1")).strip().lower()
    if raw_flag in ("0", "false", "off", "no"):
        return None
    engine = get_ppg_engine()
    if not engine.available:
        return None
    result = engine.infer(state, prediction, economics)
    return result.to_dict() if result is not None else None
