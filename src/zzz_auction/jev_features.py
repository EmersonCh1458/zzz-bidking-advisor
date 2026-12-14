"""Shared pure-NumPy feature encoder for Jev (System 1) training & inference.

Strictly reads inference-time observable fields from ``JevStatePacket`` (or its
dict dump) so Colab distillation and runtime ONNX inference stay 100% aligned
without target leakage.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, Mapping, Tuple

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


STYLE_KEYS: Tuple[str, ...] = (
    "aggressive_bidder",
    "dividend_camper",
    "stealth_sniper",
)

VENUE_FINAL_PARAMS: Dict[str, Tuple[float, float, float]] = {
    "dazhong": (80_000.0, 20_000.0, 100_000.0),
    "xingui": (250_000.0, 250_000.0, 1_000_000.0),
    "fuhao": (600_000.0, 500_000.0, 2_000_000.0),
}


def _normalize_board_grid(raw_grid: Any) -> np.ndarray:
    """Coerce ``board_grid`` into a ``(10, 12)`` float32 array in ``[0, 12]``."""
    grid = np.zeros((10, 12), dtype=np.float32)
    if not isinstance(raw_grid, (list, tuple, np.ndarray)):
        return grid
    arr = np.asarray(raw_grid, dtype=np.float32)
    if arr.ndim == 2:
        r = min(10, arr.shape[0])
        c = min(12, arr.shape[1])
        grid[:r, :c] = np.clip(arr[:r, :c], 0.0, 12.0)
    return grid


def extract_board_topology_features(grid: np.ndarray) -> np.ndarray:
    """Extract 12 deterministic spatial topology features from a 10x12 grid."""
    feats = np.zeros(12, dtype=np.float32)
    g = np.asarray(grid, dtype=np.int32)
    if g.shape != (10, 12):
        g = _normalize_board_grid(g).astype(np.int32)

    unrevealed = g == 0
    unrev_cnt = int(np.count_nonzero(unrevealed))
    rev_cnt = 120 - unrev_cnt
    feats[0] = float(rev_cnt) / 120.0
    feats[1] = float(unrev_cnt) / 120.0
    feats[2] = float(np.count_nonzero(g == 1)) / 120.0
    feats[3] = float(np.count_nonzero(g == 2)) / 120.0
    feats[4] = float(np.count_nonzero((g == 6) | (g == 7) | (g == 11) | (g == 12))) / 120.0
    feats[5] = float(np.count_nonzero(g >= 8)) / 120.0

    # 2D integral image for sliding-window unrevealed big-hole counts (2x2, 3x3, 4x4)
    ii = np.zeros((11, 13), dtype=np.int32)
    ii[1:, 1:] = unrevealed.astype(np.int32).cumsum(axis=0).cumsum(axis=1)
    for idx, k in ((6, 2), (7, 3), (8, 4)):
        box = ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]
        total_w = (10 - k + 1) * (12 - k + 1)
        feats[idx] = float(np.count_nonzero(box == k * k)) / max(1, total_w)

    # Largest unrevealed 4-connected component (pure Python lists avoid NumPy scalar overhead)
    unrev_py = unrevealed.tolist()
    visited = [[False] * 12 for _ in range(10)]
    max_cc = 0
    for r in range(10):
        row_u = unrev_py[r]
        row_v = visited[r]
        for c in range(12):
            if not row_u[c] or row_v[c]:
                continue
            dq = deque([(r, c)])
            row_v[c] = True
            cnt = 0
            while dq:
                cr, cc = dq.popleft()
                cnt += 1
                if cr > 0 and unrev_py[cr - 1][cc] and not visited[cr - 1][cc]:
                    visited[cr - 1][cc] = True
                    dq.append((cr - 1, cc))
                if cr < 9 and unrev_py[cr + 1][cc] and not visited[cr + 1][cc]:
                    visited[cr + 1][cc] = True
                    dq.append((cr + 1, cc))
                if cc > 0 and unrev_py[cr][cc - 1] and not visited[cr][cc - 1]:
                    visited[cr][cc - 1] = True
                    dq.append((cr, cc - 1))
                if cc < 11 and unrev_py[cr][cc + 1] and not visited[cr][cc + 1]:
                    visited[cr][cc + 1] = True
                    dq.append((cr, cc + 1))
            if cnt > max_cc:
                max_cc = cnt
    feats[9] = float(max_cc) / 120.0

    center_rev = int(np.count_nonzero(~unrevealed[2:8, 2:10]))
    feats[10] = float(center_rev) / 48.0
    feats[11] = float(rev_cnt - center_rev) / 72.0
    return feats


def encode_snapshot_v6(packet: Any) -> Dict[str, np.ndarray]:
    """Encode a ``JevStatePacket`` or snapshot dict into v6 multi-modal tensors.

    Returns a dict with:
        - ``state_vec``: ``(1, 1, 96)`` float32
        - ``query_vecs``: ``(1, 3, 16)`` float32
        - ``board_grid``: ``(1, 1, 10, 12)`` float32 (normalized ``[0, 1]``)
        - ``flat_vec``: ``(1, 144)`` float32 (``state_vec`` + flattened ``query_vecs``)
    """
    snap = _as_dict(packet)
    s_v3, q_v3 = encode_snapshot(snap)
    s96 = np.zeros(96, dtype=np.float32)
    s96[:54] = s_v3[0, 0, :54]

    rmin = float(snap.get("ref_min") or 0.0)
    rmax = float(snap.get("ref_max") or 0.0)
    scale = max(1.0, rmax - rmin) if rmax > rmin else 1e6

    # 54:64 -> cell-size & density slots aligned with SimEngineV2
    bs = _as_dict(snap.get("board_summary") or {})
    s96[54] = min(1.5, float(bs.get("detected_cells") or 0.0) / 120.0)
    s96[55] = min(1.0, float(bs.get("grey_big_items") or 0.0) / 20.0)
    s96[56] = min(1.5, float(bs.get("total_items") or 0.0) / 40.0)
    by_csz = _as_dict(bs.get("by_cell_size_counts") or bs.get("by_cell_size") or {})
    for ci, csz in enumerate(("1", "2", "3", "4", "6", "8", "9")):
        raw_val = by_csz.get(csz)
        if isinstance(raw_val, Mapping):
            val = float(raw_val.get("count") or 0.0)
        else:
            val = float(raw_val or 0.0)
        s96[57 + ci] = min(1.0, val / 20.0)

    # 64:76 -> P2..P4 dynamic opponent posteriors (9) + 3 aggregate pressures
    post_raw = _as_dict(snap.get("opponent_posteriors") or {})
    idx = 64
    agg_probs = [0.0, 0.0, 0.0]
    max_sniper = 0.0
    for seat in (2, 3, 4):
        seat_post = _as_dict(post_raw.get(seat) or post_raw.get(str(seat)) or {})
        for si, skey in enumerate(STYLE_KEYS):
            p = float(seat_post.get(skey, 1.0 / 3.0))
            p = max(0.0, min(1.0, p))
            s96[idx + si] = p
            agg_probs[si] += p / 3.0
            if skey == "stealth_sniper" and p > max_sniper:
                max_sniper = p
        idx += 3
    s96[73] = agg_probs[0]
    s96[74] = agg_probs[1]
    s96[75] = max_sniper

    # 76:84 -> S2 valuation quantiles normalized by interval scale
    s2q = _as_dict(snap.get("s2_quantiles") or {})
    for qi, qkey in enumerate(
        ("expected", "median", "p10", "p25", "p75", "p90", "known_expected")
    ):
        s96[76 + qi] = min(5.0, max(0.0, float(s2q.get(qkey) or 0.0) / scale))
    s96[83] = min(1.5, max(0.0, float(s2q.get("unknown_cells") or 0.0) / 120.0))

    # 84:96 -> 10x12 spatial topology features
    grid = _normalize_board_grid(snap.get("board_grid"))
    s96[84:96] = extract_board_topology_features(grid)

    state_vec = s96[None, None, :]
    query_vecs = np.asarray(q_v3, dtype=np.float32).copy()
    if normalize_phase(snap.get("phase")) == "最终拍卖" and not (snap.get("clue_offers") or []):
        venue = str(snap.get("venue") or "fuhao")
        min_open, step1, step2 = VENUE_FINAL_PARAMS.get(
            venue, VENUE_FINAL_PARAMS["fuhao"]
        )
        top = float(snap.get("final_top") or 0.0)
        bids_left = float(snap.get("final_bids_left") if snap.get("final_bids_left") is not None else 5.0)
        b1 = top + step1 if top > 0.0 else min_open
        b2 = top + step2 if top > 0.0 else min_open + step1
        mid_ref = 0.5 * (rmin + rmax) if rmax > rmin else scale
        action_bids = (0.0, b1, b2)
        for ci, act_bid in enumerate(action_bids):
            query_vecs[0, ci, 0] = 1.0
            query_vecs[0, ci, 1] = float(ci + 1) / 3.0
            query_vecs[0, ci, 2] = -1.0  # final-phase action slot marker
            query_vecs[0, ci, 3] = 0.0 if ci == 0 else (0.5 if ci == 1 else 1.0)
            query_vecs[0, ci, 4] = min(5.0, act_bid / scale)
            query_vecs[0, ci, 5] = min(5.0, top / scale)
            query_vecs[0, ci, 6] = 0.0 if ci == 0 else 1.0
            query_vecs[0, ci, 7] = max(0.0, min(1.0, bids_left / 5.0))
            query_vecs[0, ci, 8] = (
                max(-2.0, min(2.0, (mid_ref - act_bid) / scale)) if ci > 0 else 0.0
            )
            query_vecs[0, ci, 9] = min(5.0, max(0.0, act_bid - rmin) / scale)
    board_tensor = (grid / 12.0)[None, None, :, :]
    flat_vec = np.concatenate(
        [s96, query_vecs.reshape(-1)], axis=0
    )[None, :].astype(np.float32)
    return {
        "state_vec": state_vec,
        "query_vecs": query_vecs,
        "board_grid": board_tensor,
        "flat_vec": flat_vec,
    }
