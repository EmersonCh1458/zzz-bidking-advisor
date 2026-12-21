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

from .models import ClueOffer, FinalBidState, MatchState, PredictionResult
from .policy import VenueEconomics

MODEL_RELATIVE_PATH = Path("data") / "models" / "zzz_ppg_policy_v5_best.onnx"
MODEL_ENV_OVERRIDE = "ZZZ_PPG_MODEL_PATH"
SHADOW_ENABLE_ENV = "ZZZ_PPG_SHADOW_ENABLED"

EARLY_MODEL_RELATIVE_PATHS: Dict[str, Path] = {
    "buy": Path("data") / "models" / "zzz_ppg_buy_v5_best.onnx",
    "auc": Path("data") / "models" / "zzz_ppg_auc_v5_best.onnx",
    "snipe": Path("data") / "models" / "zzz_ppg_snipe_v5_best.onnx",
}
EARLY_MODEL_ENV_OVERRIDES: Dict[str, str] = {
    "buy": "ZZZ_PPG_BUY_MODEL_PATH",
    "auc": "ZZZ_PPG_AUC_MODEL_PATH",
    "snipe": "ZZZ_PPG_SNIPE_MODEL_PATH",
}

LOW_FLOOR_GUARD_RATIO = 0.05
LOW_FLOOR_OVERESTIMATE_MULT = 3.0
DEBIAS_WARN_THRESHOLD = 0.25

# Exact feature tables from ``zzz_gpu_ppg_sim_v5.py``.
OP_INTRINSIC_SCORE = np.array(
    [
        1.00,
        0.85,
        0.72,
        0.65,
        0.55,
        0.50,
        0.35,
        0.38,
        0.78,
        0.74,
        0.84,
        0.62,
        0.58,
        0.45,
        0.82,
        0.80,
        0.54,
    ],
    dtype=np.float64,
)
_V_SNIPE_FALLBACK: Dict[str, Tuple[float, ...]] = {
    "dazhong": (0.0, 0.0, 30_000.0, 20_000.0, 10_000.0),
    "xingui": (0.0, 0.0, 150_000.0, 100_000.0, 50_000.0),
    "fuhao": (0.0, 0.0, 300_000.0, 200_000.0, 100_000.0),
}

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


def resolve_ppg_early_model_path(kind: str, model_path: Optional[Path] = None) -> Path:
    if kind not in EARLY_MODEL_RELATIVE_PATHS:
        raise ValueError(f"Unknown PPG early head kind: {kind!r}")
    if model_path is not None:
        return Path(model_path).expanduser()
    env_path = os.environ.get(EARLY_MODEL_ENV_OVERRIDES[kind])
    if env_path:
        return Path(env_path).expanduser()

    relative = EARLY_MODEL_RELATIVE_PATHS[kind]
    candidates = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / relative)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / relative)
    candidates.append(Path(__file__).resolve().parents[2] / relative)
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
    est_value: int = 0
    floor_value: int = 0
    debias_ratio: float = 0.0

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
            "est_value": int(self.est_value),
            "floor_value": int(self.floor_value),
            "debias_ratio": round(self.debias_ratio, 4),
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
    table_high = float(max(rank_bids, default=0))
    has_rankings = bool(panel.rankings or panel.rank_bid_values)
    cur_high = max(table_high, my_bid)
    opp_verified_first = bool(
        panel.rankings
        and panel.rankings[0].player_verified
        and not panel.rankings[0].is_self
    )
    is_leader = (
        1.0
        if (
            not panel.must_raise
            and not opp_verified_first
            and (not has_rankings or table_high > 0)
            and (bool(panel.is_leading) or (table_high > 0 and my_bid >= table_high))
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
        floor_value = int(round(float(prediction.known_min or 0.0)))
        est_value = max(floor_value, int(round(ev + debias_amt)))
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
            raw_target = base_bid + steps[act_idx]
            target_bid = int(round(raw_target / 10_000.0) * 10_000)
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
            est_value=est_value,
            floor_value=floor_value,
            debias_ratio=debias_ratio,
        )


# ---------------------------------------------------------------------------
# PPG v5 early-game Shadow heads (Buy / Auction / Snipe), telemetry only.
# ---------------------------------------------------------------------------


def _off_d(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _offer_star(offer: Any) -> int:
    quality = _off_d(offer, "quality", 1)
    try:
        star = int(quality)
    except (TypeError, ValueError):
        star = 1
    return max(1, min(6, star))


def _offer_op_index(offer: Any) -> int:
    """Map a production ClueOffer to the simulator's OP index 0..16."""
    scope = str(_off_d(offer, "target_scope", "") or "").strip().lower()
    raw_dims = _off_d(offer, "reveal_dims", ()) or ()
    if isinstance(raw_dims, str):
        raw_dims = (raw_dims,)
    dims = " ".join(str(d).strip().lower() for d in raw_dims)
    raw = str(_off_d(offer, "raw_text", "") or _off_d(offer, "text", "") or "")

    def _has_dim(*keys: str) -> bool:
        return any(k in dims for k in keys)

    has_outline = _has_dim("outline", "轮廓", "外形")
    has_quality = _has_dim("quality", "品质", "品级")
    has_category = _has_dim("category", "品类", "类别", "类型")
    has_value = _has_dim("value", "价值", "价格", "总价", "均价")

    def _random_from_dims() -> int:
        flags = (has_outline, has_quality, has_category, has_value)
        mapping = {
            (True, True, True, True): 0,
            (True, True, True, False): 1,
            (True, True, False, False): 2,
            (True, False, True, False): 3,
            (False, True, True, False): 4,
            (True, False, False, False): 5,
            (False, True, False, False): 6,
            (False, False, True, False): 7,
        }
        return mapping.get(flags, 0)

    def _from_text() -> int:
        if any(k in raw for k in ("最大格", "最大格子", "最大格数")):
            return 10
        if any(k in raw for k in ("最高品质", "最高品级", "最高星级")):
            return 13
        if "特定品质" in raw or "指定品质" in raw:
            return 9
        if "特定品类" in raw or "指定品类" in raw or "指定类别" in raw:
            return 8
        if "特定格数" in raw or "指定格数" in raw or "指定格子" in raw:
            return 16
        if any(k in raw for k in ("总价值", "平均价值", "总价", "均价", "价值合计")):
            if any(k in raw for k in ("品类", "类别")):
                return 15
            if any(k in raw for k in ("品质", "品级")):
                return 14
        if any(k in raw for k in ("格数", "占格", "格子", "总格")):
            if any(k in raw for k in ("品质", "品级")):
                return 12
        if any(k in raw for k in ("数量", "几个", "几件", "件数")):
            if any(k in raw for k in ("品质", "品级")):
                return 11
            return 11
        return _random_from_dims()

    if scope in ("highest_quality", "max_quality", "top_quality"):
        return 13
    if scope == "specific_size":
        return 16
    if scope == "specific_category":
        if has_value or any(
            k in raw for k in ("总价值", "平均价值", "总价", "均价", "价值")
        ):
            return 15
        return 8
    if scope == "specific_quality":
        if _has_dim("cell", "cells", "格数") or any(
            k in raw for k in ("总格数", "占格", "格子", "几格")
        ):
            return 12
        if has_value or any(
            k in raw for k in ("总价值", "平均价值", "总价", "均价", "价值")
        ):
            return 14
        if _has_dim("count", "数量") or any(
            k in raw for k in ("数量", "个数", "几件", "件数", "总数")
        ):
            return 11
        return 9
    if scope in ("random", "random_clue", ""):
        if dims:
            return _random_from_dims()
        return _from_text()
    return _from_text()


def _offer_price(offer: Any) -> float:
    for key in ("next_bid", "price", "current_bid", "high_bid"):
        value = _off_d(offer, key, None)
        try:
            num = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(num) and num > 0:
            return num
    return 0.0


def _ordered_offers(offers: Any) -> list:
    items = list(offers or ())
    indexed = list(enumerate(items))

    def _sort_key(pair: Tuple[int, Any]) -> Tuple[int, int]:
        idx, item = pair
        raw = _off_d(item, "card_index", idx)
        try:
            card_idx = int(raw)
        except (TypeError, ValueError):
            card_idx = idx
        return card_idx, idx

    indexed.sort(key=_sort_key)
    return [item for _, item in indexed[:3]]


def _state_round_offers(state: MatchState, offer_type: str) -> list:
    raw = getattr(state, "round_offers", None) or ()
    if isinstance(raw, Mapping):
        raw = list(raw.values())
    matched = []
    for offer in raw:
        kind = str(_off_d(offer, "offer_type", "") or "").strip().lower()
        if offer_type == "buy" and kind in ("buy", "clue_buy", "cluebuy", "purchase"):
            matched.append(offer)
        elif offer_type == "auction" and kind in (
            "auction",
            "clue_auction",
            "clueauction",
        ):
            matched.append(offer)
    return matched


def _self_player(state: MatchState) -> Any:
    players = getattr(state, "players", None) or ()
    for player in players:
        if (
            bool(_off_d(player, "is_self", False))
            or int(_off_d(player, "seat", 0) or 0) == 1
        ):
            return player
    return None


def _self_slug(state: MatchState) -> str:
    player = _self_player(state)
    if player is None:
        return ""
    return str(_off_d(player, "character_slug", "") or "").strip().lower()


def _self_is_fioni(state: MatchState) -> bool:
    slug = _self_slug(state)
    return bool(slug) and ("fioni" in slug or "菲奥妮" in slug)


def _self_is_pelios(state: MatchState) -> bool:
    slug = _self_slug(state)
    return bool(slug) and ("pelios" in slug or "佩莉" in slug or "佩利" in slug)


def _behavior_map(state: MatchState) -> Dict[int, Mapping[str, Any]]:
    rows = getattr(state, "behavior", None) or getattr(state, "players_behavior", ())
    if isinstance(rows, Mapping):
        rows = list(rows.values())
    result: Dict[int, Mapping[str, Any]] = {}
    for row in rows or ():
        if hasattr(row, "model_dump"):
            row_d = row.model_dump()
        elif isinstance(row, Mapping):
            row_d = dict(row)
        else:
            row_d = {}
        try:
            seat_num = int(row_d.get("seat") or 0)
        except (TypeError, ValueError):
            continue
        if seat_num in (1, 2, 3, 4):
            result[seat_num] = row_d
    return result


def build_early_obs_v5(
    state: MatchState,
    prediction: PredictionResult,
    economics: VenueEconomics,
    round_num: Optional[int] = None,
    step_idx: int = 0,
) -> np.ndarray:
    """Encode the 33-dim early-game observation exactly like sim v5."""
    venue_key = str(getattr(state, "venue", "fuhao") or "fuhao").strip().lower()
    vid, default_entry, cap, default_min_b, default_step_s, default_step_l = (
        _VENUE_CONFIG.get(venue_key, _VENUE_CONFIG["fuhao"])
    )
    entry = float(getattr(economics, "entry_fee", 0.0) or default_entry)
    min_b = float(getattr(economics, "final_min_bid", 0.0) or default_min_b)
    bid_steps = sorted(
        int(s) for s in (getattr(economics, "bid_steps", ()) or ()) if int(s) > 0
    )
    step_s = float(bid_steps[0]) if bid_steps else default_step_s
    step_l = float(bid_steps[-1]) if len(bid_steps) >= 2 else default_step_l
    steps = (0.0, step_s, 2.0 * step_s, step_l, 2.0 * step_l)

    panel = getattr(state, "final_bid_state", None) or FinalBidState()
    ev = float(prediction.expected_total or 0.0)
    kmin = float(prediction.known_min or 0.0)
    kmax = float(prediction.known_max or max(ev * 1.5, kmin))
    kmin_ratio = min(1.0, max(0.0, kmin / max(ev, 1.0)))
    unc = min(2.0, max(0.0, (kmax - kmin) / max(ev, 1.0)))

    sunk = float(getattr(state, "sunk_cost", 0.0) or 0.0)
    balance_raw = getattr(state, "player_balance", None)
    if balance_raw is None or float(balance_raw) <= 0:
        balance = cap * 1.5
    else:
        balance = float(balance_raw)
    bids_left = max(
        0,
        min(
            5,
            int(panel.remaining_bids if panel.remaining_bids is not None else 5),
        ),
    )
    my_bid = float(panel.my_bid or 0.0)
    rank_bids = [int(r.bid or 0) for r in (panel.rankings or ()) if int(r.bid or 0) > 0]
    if panel.rank_bid_values:
        rank_bids.extend(int(v) for v in panel.rank_bid_values if int(v) > 0)
    table_high = float(max(rank_bids, default=0))
    has_rankings = bool(panel.rankings or panel.rank_bid_values)
    cur_high = max(table_high, my_bid)
    opp_verified_first = bool(
        panel.rankings
        and panel.rankings[0].player_verified
        and not panel.rankings[0].is_self
    )
    is_leader = (
        1.0
        if (
            not panel.must_raise
            and not opp_verified_first
            and (not has_rankings or table_high > 0)
            and (bool(panel.is_leading) or (table_high > 0 and my_bid >= table_high))
        )
        else 0.0
    )
    has_bid = 1.0 if my_bid > 0 else 0.0
    next_min = max(min_b, cur_high + step_s) if cur_high > 0 else min_b
    if round_num is None:
        round_num = getattr(state, "round_num", 0) or 0
    try:
        round_r = int(round_num)
    except (TypeError, ValueError):
        round_r = 0
    round_r = max(0, min(4, round_r))
    step = max(0, min(5, int(step_idx)))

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
        step / 8.0,
        float(round_r) / 4.0,
    ]
    venue_oh = [1.0 if vid == j else 0.0 for j in range(3)]

    seat_final_bids: Dict[int, float] = {}
    for r in getattr(panel, "rankings", ()) or ():
        if not getattr(r, "is_self", False) and int(getattr(r, "bid", 0) or 0) > 0:
            p_str = str(getattr(r, "player", "") or "")
            for s in (2, 3, 4):
                if f"{s}P" in p_str.upper():
                    seat_final_bids[s] = max(seat_final_bids.get(s, 0.0), float(r.bid))

    beh_map = _behavior_map(state)
    entry_unit = max(entry, 10_000.0)
    opp_f: list = []
    for seat in (2, 3, 4):
        b = beh_map.get(seat)
        if b:
            auc_wins = min(1.0, float(b.get("clues_won") or 0) / 6.0)
            high_star = min(1.0, float(b.get("known_clue_count") or 0) / 4.0)
            spend = min(3.0, (float(b.get("spent_est") or 0) / entry_unit) / 3.0)
            sniped = 1.0 if (b.get("sniped_rounds") or []) else 0.0
            fbid = min(3.0, seat_final_bids.get(seat, 0.0) / cap)
        else:
            # Simulator initial state before any public auction observation.
            auc_wins = 0.0
            high_star = 0.0
            spend = 0.0
            sniped = 0.0
            fbid = 0.0
        opp_f.extend([auc_wins, high_star, spend, sniped, fbid])

    return np.array([self_f + venue_oh + opp_f], dtype=np.float32)


def encode_buy_card_feats(offers: Any, is_free: bool = False) -> np.ndarray:
    """Encode up to 3 buy clue cards into sim-v5 ``card_feats`` (1, 12)."""
    cards = _ordered_offers(offers)
    ops = np.zeros(3, dtype=np.float64)
    stars = np.zeros(3, dtype=np.float64)
    intrinsic = np.zeros(3, dtype=np.float64)
    valid = np.zeros(3, dtype=np.float64)
    for i, offer in enumerate(cards):
        op = _offer_op_index(offer)
        ops[i] = float(op) / 16.0
        stars[i] = float(_offer_star(offer)) / 6.0
        intrinsic[i] = float(OP_INTRINSIC_SCORE[op])
        valid[i] = 1.0
    free = np.full(3, 1.0 if is_free else 0.0, dtype=np.float64) * valid
    feats = np.concatenate([ops, stars, intrinsic, free]).reshape(1, 12)
    return feats.astype(np.float32)


def encode_auction_card_feats(
    offers: Any,
    economics: VenueEconomics,
    balance: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode auction cards + pass/bid mask exactly like sim v5."""
    venue_key = str(getattr(economics, "venue", "fuhao") or "fuhao").lower()
    _, default_entry, _, _, _, _ = _VENUE_CONFIG.get(venue_key, _VENUE_CONFIG["fuhao"])
    entry = float(getattr(economics, "entry_fee", 0.0) or default_entry)
    entry_unit = max(entry, 10_000.0)

    cards = _ordered_offers(offers)
    ops = np.zeros(3, dtype=np.float64)
    stars = np.zeros(3, dtype=np.float64)
    intrinsic = np.zeros(3, dtype=np.float64)
    prices = np.zeros(3, dtype=np.float64)
    can_bid = [False, False, False]
    any_self_leading = False
    for o in cards:
        bidder = _off_d(o, "current_bidder_seat", None)
        try:
            if bidder is not None and int(bidder) == 1:
                any_self_leading = True
                break
        except (TypeError, ValueError):
            pass
        raw_leader = _off_d(o, "leader", None)
        if isinstance(raw_leader, str) and raw_leader.strip().lower() in (
            "1p",
            "1",
            "self",
            "seat1",
        ):
            any_self_leading = True
            break
        if raw_leader is True:
            any_self_leading = True
            break
    for i, offer in enumerate(cards):
        op = _offer_op_index(offer)
        ops[i] = float(op) / 16.0
        stars[i] = float(_offer_star(offer)) / 6.0
        intrinsic[i] = float(OP_INTRINSIC_SCORE[op])
        price = _offer_price(offer)
        prices[i] = price / entry_unit
        locked = bool(_off_d(offer, "locked", False))
        bidder = int(_off_d(offer, "current_bidder_seat", 0) or 0)
        affordable = balance is None or price <= float(balance)
        can_bid[i] = bool(
            not locked and not any_self_leading and bidder != 1 and affordable
        )
    feats = np.concatenate([ops, stars, intrinsic, prices]).reshape(1, 12)
    mask = np.array([[True, can_bid[0], can_bid[1], can_bid[2]]], dtype=bool)
    return feats.astype(np.float32), mask


def encode_snipe_feats(
    state: MatchState,
    economics: VenueEconomics,
    round_num: Optional[int] = None,
) -> np.ndarray:
    """Encode sim-v5 ``snipe_feats`` (1, 3)."""
    venue_key = str(getattr(state, "venue", "fuhao") or "fuhao").lower()
    _, _, cap, _, _, _ = _VENUE_CONFIG.get(venue_key, _VENUE_CONFIG["fuhao"])
    if round_num is None:
        round_num = getattr(state, "round_num", 0) or 0
    try:
        r = int(round_num)
    except (TypeError, ValueError):
        r = 0
    r_clamped = max(0, min(4, r))
    fallback_table = _V_SNIPE_FALLBACK.get(venue_key, _V_SNIPE_FALLBACK["fuhao"])
    fallback = float(fallback_table[r_clamped])
    raw_costs = getattr(economics, "early_bid_costs", None) or {}
    cost = raw_costs.get(r, raw_costs.get(str(r), fallback))
    try:
        cost_f = float(cost)
    except (TypeError, ValueError):
        cost_f = fallback
    feats = np.array(
        [
            [
                max(0.0, cost_f) / max(cap, 1.0),
                float(r) / 4.0,
                1.0 if _self_is_fioni(state) else 0.0,
            ]
        ],
        dtype=np.float32,
    )
    return feats


class PpgEarlyPolicyEngine:
    """Thread-safe lazy CPU ONNX runner for the v5 early Shadow heads."""

    def __init__(
        self,
        buy_model_path: Optional[Path] = None,
        auc_model_path: Optional[Path] = None,
        snipe_model_path: Optional[Path] = None,
    ) -> None:
        self.model_paths: Dict[str, Path] = {
            "buy": resolve_ppg_early_model_path("buy", buy_model_path),
            "auc": resolve_ppg_early_model_path("auc", auc_model_path),
            "snipe": resolve_ppg_early_model_path("snipe", snipe_model_path),
        }
        self._lock = threading.Lock()
        self._sessions: Dict[str, Any] = {}
        self._attempted: set = set()
        self._errors: Dict[str, str] = {}

    def _model_available(self, kind: str) -> bool:
        return self.model_paths[kind].is_file()

    @property
    def available(self) -> bool:
        return any(self._model_available(k) for k in self.model_paths)

    @property
    def buy_available(self) -> bool:
        return self._model_available("buy")

    @property
    def auc_available(self) -> bool:
        return self._model_available("auc")

    @property
    def snipe_available(self) -> bool:
        return self._model_available("snipe")

    @property
    def error(self) -> Optional[str]:
        with self._lock:
            if not self._errors:
                return None
            return next(iter(self._errors.values()))

    def _get_session(self, kind: str) -> Any:
        with self._lock:
            if kind in self._sessions:
                return self._sessions[kind]
            if kind in self._attempted:
                return None
            self._attempted.add(kind)
            path = self.model_paths[kind]
            if not path.is_file():
                self._errors[kind] = f"PPG early {kind} model not found: {path}"
                return None
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                session = ort.InferenceSession(
                    str(path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._sessions[kind] = session
                return session
            except Exception as exc:  # pragma: no cover - optional runtime
                self._errors[kind] = str(exc)
                return None

    def _run(self, kind: str, feeds: Mapping[str, np.ndarray]) -> Optional[np.ndarray]:
        session = self._get_session(kind)
        if session is None:
            return None
        try:
            with self._lock:
                outputs = session.run(None, dict(feeds))
            return np.asarray(outputs[0], dtype=np.float64)
        except Exception as exc:
            with self._lock:
                self._errors[kind] = str(exc)
            return None

    def predict_buy(
        self,
        state: MatchState,
        prediction: PredictionResult,
        economics: VenueEconomics,
        offers: Optional[Any] = None,
        round_num: Optional[int] = None,
        is_free: bool = False,
    ) -> Optional[Dict[str, Any]]:
        buy_offers = (
            list(offers) if offers is not None else _state_round_offers(state, "buy")
        )
        obs = build_early_obs_v5(state, prediction, economics, round_num=round_num)
        feats = encode_buy_card_feats(buy_offers, is_free=is_free)
        logits = self._run("buy", {"obs": obs, "card_feats": feats})
        if logits is None:
            return None
        vec = logits.reshape(-1)
        if vec.size < 4:
            return None
        vec = vec[:4]
        probs = _softmax(vec)
        act_idx = int(np.argmax(vec))
        conf = float(probs[act_idx])
        is_buy = act_idx < 3
        action = "buy" if is_buy else "skip"
        card_index = act_idx + 1 if is_buy else None
        label = f"买#{card_index}" if is_buy else "跳过"
        return {
            "kind": "buy",
            "action": action,
            "action_index": act_idx,
            "card_index": card_index,
            "confidence": round(conf, 4),
            "action_probs": [round(float(p), 4) for p in probs],
            "label": label,
            "note": f"PPG影子: {label} ({conf:.0%})",
        }

    def predict_auction(
        self,
        state: MatchState,
        prediction: PredictionResult,
        economics: VenueEconomics,
        offers: Optional[Any] = None,
        round_num: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        auction_offers = (
            list(offers)
            if offers is not None
            else _state_round_offers(state, "auction")
        )
        venue_key = str(
            getattr(state, "venue", getattr(economics, "venue", "fuhao")) or "fuhao"
        ).lower()
        _, _, cap, _, _, _ = _VENUE_CONFIG.get(venue_key, _VENUE_CONFIG["fuhao"])
        balance_raw = getattr(state, "player_balance", None)
        if balance_raw is None or float(balance_raw) <= 0:
            balance = cap * 1.5
        else:
            balance = float(balance_raw)
        obs = build_early_obs_v5(state, prediction, economics, round_num=round_num)
        feats, mask = encode_auction_card_feats(
            auction_offers, economics, balance=balance
        )
        logits = self._run("auc", {"obs": obs, "cards_feats": feats, "auc_mask": mask})
        if logits is None:
            return None
        vec = logits.reshape(-1)
        if vec.size < 4:
            return None
        vec = vec[:4].copy()
        vec[~mask[0]] = -1e9
        probs = _softmax(vec)
        act_idx = int(np.argmax(vec))
        conf = float(probs[act_idx])
        is_bid = act_idx > 0 and bool(mask[0, act_idx])
        action = "bid" if is_bid else "pass"
        card_index = act_idx if is_bid else None
        label = f"拍#{card_index}" if is_bid else "让拍"
        return {
            "kind": "auction",
            "action": action,
            "action_index": act_idx,
            "card_index": card_index,
            "confidence": round(conf, 4),
            "action_probs": [round(float(p), 4) for p in probs],
            "label": label,
            "note": f"PPG影子: {label} ({conf:.0%})",
        }

    def predict_snipe(
        self,
        state: MatchState,
        prediction: PredictionResult,
        economics: VenueEconomics,
        round_num: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        obs = build_early_obs_v5(state, prediction, economics, round_num=round_num)
        feats = encode_snipe_feats(state, economics, round_num=round_num)
        logits = self._run("snipe", {"obs": obs, "snipe_feats": feats})
        if logits is None:
            return None
        vec = logits.reshape(-1)
        if vec.size < 2:
            return None
        vec = vec[:2]
        probs = _softmax(vec)
        act_idx = int(np.argmax(vec))
        conf = float(probs[act_idx])
        action = "snipe" if act_idx == 1 else "wait"
        label = "抢拍" if act_idx == 1 else "观望"
        return {
            "kind": "snipe",
            "action": action,
            "action_index": act_idx,
            "confidence": round(conf, 4),
            "action_probs": [round(float(p), 4) for p in probs],
            "label": label,
            "note": f"PPG影子: {label} ({conf:.0%})",
        }


_EARLY_ENGINE_LOCK = threading.Lock()
_EARLY_ENGINE: Optional[PpgEarlyPolicyEngine] = None


def get_ppg_early_engine(force_reload: bool = False) -> PpgEarlyPolicyEngine:
    global _EARLY_ENGINE
    with _EARLY_ENGINE_LOCK:
        if _EARLY_ENGINE is None or force_reload:
            _EARLY_ENGINE = PpgEarlyPolicyEngine()
        return _EARLY_ENGINE


def reset_ppg_early_engine() -> None:
    global _EARLY_ENGINE
    with _EARLY_ENGINE_LOCK:
        _EARLY_ENGINE = None


def _ppg_shadow_enabled() -> bool:
    raw_flag = str(os.environ.get(SHADOW_ENABLE_ENV, "1")).strip().lower()
    return raw_flag not in ("0", "false", "off", "no")


def predict_buy_shadow(
    state: MatchState,
    prediction: PredictionResult,
    economics: VenueEconomics,
    offers: Optional[Any] = None,
    round_num: Optional[int] = None,
    is_free: bool = False,
) -> Optional[Dict[str, Any]]:
    if not _ppg_shadow_enabled():
        return None
    try:
        engine = get_ppg_early_engine()
        return engine.predict_buy(
            state,
            prediction,
            economics,
            offers=offers,
            round_num=round_num,
            is_free=is_free,
        )
    except Exception:
        return None


def predict_auction_shadow(
    state: MatchState,
    prediction: PredictionResult,
    economics: VenueEconomics,
    offers: Optional[Any] = None,
    round_num: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    if not _ppg_shadow_enabled():
        return None
    try:
        engine = get_ppg_early_engine()
        return engine.predict_auction(
            state,
            prediction,
            economics,
            offers=offers,
            round_num=round_num,
        )
    except Exception:
        return None


def predict_snipe_shadow(
    state: MatchState,
    prediction: PredictionResult,
    economics: VenueEconomics,
    round_num: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    if not _ppg_shadow_enabled():
        return None
    try:
        engine = get_ppg_early_engine()
        return engine.predict_snipe(state, prediction, economics, round_num=round_num)
    except Exception:
        return None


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
