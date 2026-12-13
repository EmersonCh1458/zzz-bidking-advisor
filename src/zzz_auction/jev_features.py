"""Shared pure-NumPy feature encoder for Jev (System 1) training & inference.

Strictly reads inference-time observable fields from ``JevStatePacket`` (or its
dict dump) so Colab distillation and runtime ONNX inference stay 100% aligned
without target leakage.
"""

from __future__ import annotations

from typing import Any, Mapping, Tuple

import numpy as np

VENUES: Tuple[str, ...] = ("dazhong", "xingui", "fuhao")
PHASES: Tuple[str, ...] = (
    "线索购买",
    "公共线索",
    "线索拍卖",
    "抢拍阶段",
    "最终拍卖",
    "结算",
)
# Live OCR emits "出价阶段" for the final-bid screen; v3 was trained with that
# frame labelled "最终拍卖", so map it onto index 4 instead of carrying a
# seventh, all-zero phase.
PHASE_ALIASES: dict[str, str] = {"出价阶段": "最终拍卖"}
CHARS: Tuple[str, ...] = (
    "miyabi",
    "lemier",
    "vivian",
    "fioni",
    "kafka",
    "wanzhou",
    "yeshunguang",
    "nangongyu",
    "ellen",
    "nicole",
    "pelios",
    "severian",
)
# Legacy slugs still appear in recorded frames and older fixtures.  v3 trained
# on the canonical 12-slot order, so normalize before indexing.
CHAR_ALIASES: dict[str, str] = {
    "pelloy": "pelios",
    "perois": "pelios",
    "seve": "severian",
    "ju_fufu": "severian",
}
SCOPES: Tuple[str, ...] = (
    "highest_quality",
    "highest_value",
    "max_cells",
    "random",
    "specific_quality",
    "specific_category",
    "specific_size",
    "all_items",
    "unknown",
)
# Aggregate clue cards are the ones that describe the whole box rather than a
# single item; v3 encodes that with a dedicated query flag (dim 14).
AGGREGATE_REVEAL_DIMS = frozenset(
    {
        "count",
        "total_value",
        "avg_value",
        "total_cells",
        "cell_avg_value",
        "aggregate",
    }
)
AGGREGATE_TARGET_SCOPES = frozenset(
    {"highest_quality", "highest_value", "max_cells", "all_items"}
)
DIMS: Tuple[str, ...] = ("quality", "category", "outline", "cell_size", "full")
EVENT_TYPES: Tuple[str, ...] = (
    "buy_clue",
    "bid_clue",
    "lock_clue",
    "snipe_rush",
    "final_bid",
    "pass",
)


def normalize_char(slug: Any) -> str:
    """Return the canonical v3 character slug (empty string when unknown)."""
    value = str(slug or "").strip().lower()
    if not value:
        return ""
    return CHAR_ALIASES.get(value, value)


def normalize_phase(phase: Any) -> str:
    """Collapse legacy phase labels onto the v3 training vocabulary."""
    value = str(phase or "").strip()
    return PHASE_ALIASES.get(value, value)


def _as_dict(obj: Any) -> Mapping[str, Any]:
    if isinstance(obj, Mapping):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return {}


def encode_snapshot(packet: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Encode a ``JevStatePacket`` or snapshot dict into ``(state_vec, query_vecs)``.

    Returns:
        state_vec: ``float32`` array of shape ``(1, 1, 64)``
        query_vecs: ``float32`` array of shape ``(1, 3, 16)``
    """
    snap = _as_dict(packet)
    s = np.zeros(64, dtype=np.float32)
    idx = 0

    # 1) Venue one-hot (3)
    venue = str(snap.get("venue") or "fuhao")
    if venue in VENUES:
        s[idx + VENUES.index(venue)] = 1.0
    idx += 3

    # 2) Round & phase (7)
    s[idx] = float(snap.get("round_num") or 1) / 5.0
    idx += 1
    phase = normalize_phase(snap.get("phase"))
    if phase in PHASES:
        s[idx + PHASES.index(phase)] = 1.0
    idx += 6

    # 3) Sunk cost & reference valuation interval (4)
    rmin = float(snap.get("ref_min") or 0.0)
    rmax = float(snap.get("ref_max") or 0.0)
    scale = max(1.0, rmax - rmin) if rmax > rmin else 1e6
    s[idx] = min(5.0, float(snap.get("sunk_cost") or 0.0) / scale)
    s[idx + 1] = min(5.0, rmin / 1e7)
    s[idx + 2] = min(5.0, rmax / 1e7)
    s[idx + 3] = min(5.0, scale / 1e7)
    idx += 4

    # 4) Public board summary & revealed item value (10)
    bs = _as_dict(snap.get("board_summary") or {})
    s[idx] = float(bs.get("items_detected") or 0) / 30.0
    s[idx + 1] = float(bs.get("solid_items") or 0) / 30.0
    s[idx + 2] = float(bs.get("dashed_items") or 0) / 30.0
    s[idx + 3] = float(bs.get("total_cells") or 0) / 120.0
    bq = _as_dict(bs.get("by_quality") or {})
    for qi, qname in enumerate(("C", "B", "A", "S", "Z")):
        s[idx + 4 + qi] = float(bq.get(qname) or 0) / 20.0
    s[idx + 9] = float(len(bs.get("exhausted_qualities") or [])) / 5.0
    idx += 10

    # 5) Seat characters & per-seat cumulative behavior (4 * 5 = 20)
    seat_chars = list(snap.get("seat_characters") or [])
    beh_map = {}
    for row in snap.get("players_behavior") or []:
        row_d = _as_dict(row)
        beh_map[int(row_d.get("seat") or 0)] = row_d
    for seat in range(1, 5):
        raw_slug = seat_chars[seat - 1] if seat - 1 < len(seat_chars) else None
        cslug = normalize_char(raw_slug)
        cid = (CHARS.index(cslug) + 1) / len(CHARS) if cslug in CHARS else 0.0
        b = beh_map.get(seat) or {}
        s[idx] = cid
        s[idx + 1] = min(5.0, float(b.get("spent_est") or 0) / scale)
        s[idx + 2] = float(b.get("clues_won") or 0) / 10.0
        s[idx + 3] = float(b.get("known_clue_count") or 0) / 10.0
        s[idx + 4] = float(len(b.get("sniped_rounds") or [])) / 4.0
        idx += 5

    # 6) Recent event stream summary (10)
    evs = list(snap.get("recent_events") or [])
    s[idx] = min(1.0, len(evs) / 20.0)
    denom = max(1, len(evs))
    for ei, etype in enumerate(EVENT_TYPES):
        s[idx + 1 + ei] = (
            sum(1 for ev in evs if _as_dict(ev).get("event_type") == etype) / denom
        )
    s[idx + 7] = sum(1 for ev in evs if _as_dict(ev).get("is_self")) / denom
    # Observable revealed known value normalized by valuation scale
    s[idx + 8] = min(5.0, float(bs.get("known_value") or 0) / scale)
    s[idx + 9] = float(bs.get("full_info_items") or 0) / 30.0
    # v3 (``jev_micro_v3_res_cross_attn_int8.onnx``) was trained with state dims
    # 54:64 pinned to 0.0.  Do not fill them here or the INT8 input distribution
    # diverges from training.

    # 7) Right-side clue offers -> parallel query vectors (3, 16)
    q = np.zeros((3, 16), dtype=np.float32)
    for ci, raw_offer in enumerate(list(snap.get("clue_offers") or [])[:3]):
        offer = _as_dict(raw_offer)
        q[ci, 0] = 1.0
        q[ci, 1] = float(offer.get("card_index") or (ci + 1)) / 3.0
        q[ci, 2] = 1.0 if offer.get("offer_type") == "auction" else 0.0
        q[ci, 3] = float(offer.get("quality") or 0) / 6.0
        q[ci, 4] = min(5.0, float(offer.get("price") or 0) / scale)
        q[ci, 5] = min(5.0, float(offer.get("current_bid") or 0) / scale)
        q[ci, 6] = 1.0 if offer.get("current_bidder_seat") == 1 else 0.0
        q[ci, 7] = float(offer.get("reveal_count") or 0) / 6.0
        sc = str(offer.get("target_scope") or "unknown")
        q[ci, 8] = (SCOPES.index(sc) + 1) / len(SCOPES) if sc in SCOPES else 0.0
        rdims = list(offer.get("reveal_dims") or [])
        for di, dname in enumerate(DIMS):
            if dname in rdims:
                q[ci, 9 + di] = 1.0
        q[ci, 14] = (
            1.0 if any(dname in AGGREGATE_REVEAL_DIMS for dname in rdims) else 0.0
        )
        q[ci, 15] = 1.0 if sc in AGGREGATE_TARGET_SCOPES else 0.0

    return s[None, None, :], q[None, :, :]
