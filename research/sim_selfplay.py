"""Standalone Self-Play Simulator v2 (R1~R4 + Final Auction) for System 1 (jev_micro).

Calibrated against:
  - 20 full 1080p-verified gameplay matches (6 videos, 95m47s)
  - 16 real settlement trajectories (settlements.jsonl)

Key fixes over legacy research/sim_selfplay.py:
  1. 10x12 cell-budget board packing (96~118 cells, 20~36 items) instead of fixed 18 items.
  2. Complete 3-stage round loop: Personal Buy -> Public Clue (GIVEN) -> Clue Auction (BID).
  3. Full 1*~6* clue catalog with 6 icon families and aggregate/extreme clues
     (total counts, total cells, category total value, avg unit value, Z-tier, highest quality/value).
  4. True star-tiered clue auction pricing (Fuhao 1k~6k, Xingui 1k~2.6k, Dazhong 600~1k)
     and realistic opponent clue bidding (fixes 10x~30x inflated legacy bids).
  5. True snipe mechanics: R1 locked, R2/R3/R4 3:2:1 cost decay, finishes personal buy
     before entering snipe stage with a 2*~6* private clue.
  6. Multi-round opponent vs opponent bidding in Final Auction even when 1P passes;
     candidate bids anchored to max(final_top, final_min_bid).
  7. Exact settlement: winner = final_leader_seat; 25% loss dividend paid ONLY to
     losing seats that placed >= 1 final bid, symmetrically for both 1P and opponents.
  8. Active hero passives (wanzhou, kafka, lemier, yeshunguang, miyabi, severian,
     vivian, fioni, pelios, nangongyu, ellen, nicole) mutating real board knowledge.
  9. Zero quality leakage in partial reveals; exact _Runtime deepcopy in counterfactuals.
 10. Per-card counterfactual rollout labels (card_pos_probs[3], card_snipe_probs[3],
     card_mask[3], card_ev_delta[3]) with a mixed rollout policy pool + Domain Randomization.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG_PATH = REPO_ROOT / "data" / "bidking_collectibles.json"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "sim_config.json"
DEFAULT_OUT_PATH = REPO_ROOT / "research" / "sim_selfplay_out.jsonl"

QUALITY_LABELS: Dict[int, str] = {1: "C", 2: "B", 3: "A", 4: "S", 5: "Z"}
CATEGORY_NAMES: Dict[int, str] = {
    1: "战术装备",
    2: "工业物资",
    3: "珠宝饰品",
    4: "音像文件",
    5: "收藏纪念",
    6: "日用服饰",
}

VENUES: Tuple[str, ...] = ("dazhong", "xingui", "fuhao")
PHASES: Tuple[str, ...] = (
    "线索购买",
    "公共线索",
    "线索拍卖",
    "抢拍阶段",
    "最终拍卖",
    "结算",
)
# Aligned with hero_skills.py (canonical pelios/severian; legacy aliases accepted below)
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

# Legacy spellings accepted at API boundaries (mirrors hero_skills.SLUG_ALIASES).
SLUG_ALIASES: Dict[str, str] = {
    "pelloy": "pelios",
    "perois": "pelios",
    "seve": "severian",
    "ju_fufu": "severian",
}


def canonical_slug(slug: Optional[str]) -> Optional[str]:
    """Normalise a hero slug to its canonical pelios/severian form."""
    if slug is None:
        return None
    value = str(slug).strip().lower()
    return SLUG_ALIASES.get(value, value)


SCOPES: Tuple[str, ...] = (
    "highest_quality",
    "highest_value",
    "max_cells",
    "random",
    "specific_quality",
    "specific_category",
    "specific_size",
    "all_items",
    "random_category",
    "unknown",
)
DIMS: Tuple[str, ...] = ("quality", "category", "outline", "cell_size", "full")
AGG_DIMS: Tuple[str, ...] = (
    "count",
    "total_value",
    "avg_value",
    "value",
    "total_cells",
)
EVENT_TYPES: Tuple[str, ...] = (
    "buy_clue",
    "bid_clue",
    "lock_clue",
    "snipe_rush",
    "final_bid",
    "pass",
)

VENUE_TIER_PROBS: Dict[str, Dict[str, Any]] = {
    "fuhao": {
        "value_decay_alpha": 0.14,
        "tier_probs": {1: 0.130, 2: 0.128, 3: 0.373, 4: 0.326, 5: 0.043},
    },
    "xingui": {
        "value_decay_alpha": 0.65,
        "tier_probs": {1: 0.44, 2: 0.36, 3: 0.16, 4: 0.035, 5: 0.005},
    },
    "dazhong": {
        "value_decay_alpha": 0.65,
        "tier_probs": {1: 0.62, 2: 0.28, 3: 0.09, 4: 0.01, 5: 0.0},
    },
}


@dataclass(frozen=True)
class Item:
    item_id: int
    name: str
    value: int
    quality: int  # 1..5 (C..Z)
    category_id: int  # 1..6
    category_name: str
    rows: int
    cols: int
    occupied_cells: int


class Catalog:
    def __init__(self, path: Path, venue: str = "fuhao") -> None:
        self.items: List[Item] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                ss = raw["shape_size"]
                self.items.append(
                    Item(
                        item_id=int(raw["item_id"]),
                        name=str(raw["name"]).strip(),
                        value=int(raw["value"]),
                        quality=int(raw["quality"]),
                        category_id=int(raw["category_id"]),
                        category_name=str(raw["category_name"]).strip(),
                        rows=int(ss[0]),
                        cols=int(ss[1]),
                        occupied_cells=int(raw["occupied_cells"]),
                    )
                )
        self.venue = venue
        self._weights: List[float] = []
        self._by_quality: Dict[int, List[int]] = {}
        self._by_category: Dict[int, List[int]] = {}
        self._by_cells: Dict[int, List[int]] = {}
        for it in self.items:
            self._by_quality.setdefault(it.quality, []).append(it.value)
            self._by_category.setdefault(it.category_id, []).append(it.value)
            self._by_cells.setdefault(it.occupied_cells, []).append(it.value)
        self.set_venue(venue)

    def set_venue(self, venue: str) -> None:
        self.venue = venue if venue in VENUE_TIER_PROBS else "fuhao"
        prof = VENUE_TIER_PROBS[self.venue]
        alpha = float(prof["value_decay_alpha"])
        tier_probs = prof["tier_probs"]

        def _raw(it: Item) -> float:
            sf = 1.0 / (it.occupied_cells**0.35)
            vf = 1.0 / ((max(1000, it.value) / 100000.0) ** alpha)
            return sf * vf

        totals: Dict[int, float] = {}
        for it in self.items:
            totals[it.quality] = totals.get(it.quality, 0.0) + _raw(it)
        norms = {q: tier_probs.get(q, 0.0) / max(1e-9, t) for q, t in totals.items()}
        self._weights = [norms.get(it.quality, 0.0) * _raw(it) for it in self.items]

    def sample_board(self, rng: random.Random, cfg_board: Dict[str, Any]) -> List[Item]:
        min_cells = int(cfg_board.get("min_cells", 96))
        max_cells = int(cfg_board.get("max_cells", 118))
        min_items = int(cfg_board.get("min_items", 20))
        max_items = int(cfg_board.get("max_items", 36))
        target_cells = rng.randint(min_cells, max_cells)
        board: List[Item] = []
        used = 0
        attempts = 0
        while used < target_cells and len(board) < max_items and attempts < 200:
            attempts += 1
            cand = rng.choices(self.items, weights=self._weights, k=1)[0]
            if used + cand.occupied_cells <= 120:
                board.append(cand)
                used += cand.occupied_cells
        # Ensure minimum item count if large items filled early
        while len(board) < min_items and used < 120:
            small = [it for it in self.items if it.occupied_cells <= 2]
            cand = rng.choice(small)
            if used + cand.occupied_cells <= 120:
                board.append(cand)
                used += cand.occupied_cells
            else:
                break
        return board


# Canonical 1*~6* clue templates calibrated from 20 1080p matches
CLUE_TEMPLATES: Dict[int, List[Tuple[str, str, Sequence[str], int, Optional[str]]]] = {
    # (icon, scope, dims, count, fixed_target)
    1: [
        ("outline", "random", ("outline",), 1, None),
        ("diamond", "random", ("category",), 1, None),
    ],
    2: [
        ("outline", "random", ("outline",), 2, None),
        ("outline", "random", ("outline", "category"), 1, None),
        ("outline", "max_cells", ("outline",), 1, None),
        ("diamond", "random", ("quality",), 1, None),
        ("diamond", "random", ("category",), 2, None),
        ("diamond", "random", ("category",), 3, None),
        ("diamond", "max_cells", ("category",), 1, None),
        ("diamond", "highest_quality", ("quality",), 1, None),
        ("calc", "specific_quality", ("count",), 1, "C"),
        ("coin", "specific_quality", ("total_value",), 1, "C"),
    ],
    3: [
        ("outline", "random", ("outline",), 3, None),
        ("outline", "random", ("outline", "category"), 2, None),
        ("outline", "max_cells", ("outline", "category"), 1, None),
        ("outline", "specific_category", ("outline",), 0, None),
        ("diamond", "random", ("quality",), 2, None),
        ("diamond", "random", ("category",), 4, None),
        ("diamond", "random", ("category",), 5, None),
        ("diamond", "random", ("quality", "category"), 1, None),
        ("diamond", "max_cells", ("quality", "category"), 1, None),
        ("diamond", "random_category", ("quality",), 1, None),
        ("magnifier", "random", ("outline", "quality"), 1, None),
        ("magnifier", "random", ("outline", "quality", "category"), 1, None),
        ("magnifier", "random", ("full",), 1, None),
        ("calc", "specific_quality", ("count",), 1, "B"),
        ("grid", "specific_quality", ("total_cells",), 1, "B"),
        ("grid", "highest_quality", ("cell_size",), 1, None),
        ("coin", "specific_quality", ("total_value",), 1, "B"),
        ("coin", "max_cells", ("value",), 1, None),
    ],
    4: [
        ("outline", "random", ("outline",), 4, None),
        ("outline", "random", ("outline", "category"), 3, None),
        ("outline", "random", ("outline", "category"), 4, None),
        ("outline", "highest_quality", ("outline",), 1, None),
        ("outline", "highest_value", ("outline",), 1, None),
        ("outline", "specific_category", ("outline",), 0, "3"),  # 珠宝饰品
        ("diamond", "random", ("quality",), 3, None),
        ("diamond", "random", ("category",), 6, None),
        ("diamond", "random", ("quality", "category"), 2, None),
        ("diamond", "random", ("quality", "category"), 3, None),
        ("diamond", "random_category", ("quality",), 2, None),
        ("magnifier", "random", ("outline", "quality"), 2, None),
        ("magnifier", "random", ("outline", "quality", "category"), 2, None),
        ("magnifier", "random", ("full",), 2, None),
        ("magnifier", "max_cells", ("full",), 1, None),
        ("calc", "specific_quality", ("count",), 1, "A"),
        ("grid", "specific_quality", ("total_cells",), 1, "A"),
        ("coin", "specific_size", ("avg_value",), 1, None),
        ("coin", "specific_category", ("avg_value",), 1, None),
        ("coin", "specific_quality", ("avg_value",), 1, "A"),
    ],
    5: [
        ("outline", "random", ("outline",), 5, None),
        ("outline", "random", ("outline", "category"), 5, None),
        ("outline", "highest_value", ("outline", "category"), 1, None),
        ("outline", "specific_category", ("outline",), 0, "5"),  # 收藏纪念
        ("diamond", "random", ("quality",), 4, None),
        ("diamond", "random", ("quality",), 5, None),
        ("diamond", "random", ("quality", "category"), 4, None),
        ("diamond", "random", ("quality", "category"), 5, None),
        ("magnifier", "random", ("outline", "quality"), 3, None),
        ("magnifier", "random", ("outline", "quality"), 4, None),
        ("magnifier", "random", ("outline", "quality", "category"), 3, None),
        ("magnifier", "random", ("full",), 3, None),
        ("magnifier", "specific_quality", ("outline",), 0, "S"),
        ("magnifier", "random_category", ("full",), 1, None),
        ("calc", "all_items", ("count",), 1, None),
        ("calc", "specific_quality", ("count",), 1, "S"),
        ("grid", "specific_quality", ("total_cells",), 1, "S"),
        ("coin", "specific_category", ("total_value",), 1, None),
        ("coin", "specific_quality", ("avg_value",), 1, "S"),
        ("coin", "highest_quality", ("value",), 1, None),
    ],
    6: [
        ("outline", "random", ("outline", "category"), 6, None),
        ("magnifier", "random", ("outline", "quality"), 5, None),
        ("magnifier", "random", ("outline", "quality"), 6, None),
        ("magnifier", "random", ("outline", "quality", "category"), 4, None),
        ("magnifier", "random", ("outline", "quality", "category"), 5, None),
        ("magnifier", "random", ("full",), 4, None),
        ("magnifier", "specific_quality", ("outline",), 0, "Z"),
        ("magnifier", "highest_quality", ("full",), 1, None),
        ("calc", "specific_quality", ("count",), 1, "Z"),
        ("grid", "specific_quality", ("total_cells",), 1, "Z"),
    ],
}


@dataclass
class ClueCard:
    card_index: int
    offer_type: str  # buy | auction | public | snipe
    stars: int  # 1..6
    icon: str
    target_scope: str
    target_value: Optional[str]
    reveal_count: int
    reveal_dims: List[str]
    price: int
    current_bid: int = 0
    current_bidder_seat: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "card_index": self.card_index,
            "offer_type": self.offer_type,
            "quality": self.stars,
            "icon": self.icon,
            "target_scope": self.target_scope,
            "target_value": self.target_value,
            "reveal_count": self.reveal_count,
            "reveal_dims": list(self.reveal_dims),
            "price": self.price,
            "current_bid": self.current_bid,
            "current_bidder_seat": self.current_bidder_seat,
        }


@dataclass
class SeatState:
    seat: int
    slug: str
    profile_name: str
    clue_steps_max: int
    final_mult: float
    snipe_p: float
    buy_p: float
    spent_est: int = 0
    clues_won: int = 0
    known_clue_count: int = 0
    sniped_rounds: List[int] = field(default_factory=list)
    free_clues_used: int = 0
    final_bid: int = 0
    final_bids_made: int = 0


@dataclass
class Runtime:
    rng: random.Random
    venue: str
    venue_cfg: Dict[str, Any]
    sim_cfg: Dict[str, Any]
    items: List[Item]
    true_value: int
    seats: Dict[int, SeatState]
    item_boxes: Dict[int, Tuple[int, int, int, int]] = field(default_factory=dict)
    round_num: int = 1
    phase: str = "线索购买"
    sunk_cost: int = 0
    clue_spend: int = 0
    snipe_cost: int = 0
    # Per-item revealed dimensions for 1P (no quality leakage!)
    known_dims: Dict[int, set] = field(default_factory=dict)
    # Aggregate constraints discovered by 1P
    known_total_items: Optional[int] = None
    known_quality_counts: Dict[int, int] = field(default_factory=dict)
    known_category_totals: Dict[int, int] = field(default_factory=dict)
    known_highest_quality: Optional[int] = None
    exhausted_qualities: List[int] = field(default_factory=list)
    exhausted_categories: List[int] = field(default_factory=list)
    ref_min: int = 0
    ref_max: int = 0
    offers: List[ClueCard] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)
    snipe_triggered_by: Optional[int] = None
    final_bids_left: int = 5
    final_top: int = 0
    final_leader_seat: Optional[int] = None
    opp_caps: Dict[int, int] = field(default_factory=dict)
    done: bool = False
    info: Dict[str, Any] = field(default_factory=dict)

    def fast_clone(self, new_rng: random.Random) -> "Runtime":
        return Runtime(
            rng=new_rng,
            venue=self.venue,
            venue_cfg=self.venue_cfg,
            sim_cfg=self.sim_cfg,
            items=self.items,
            true_value=self.true_value,
            item_boxes=self.item_boxes,
            seats={
                k: SeatState(
                    seat=v.seat,
                    slug=v.slug,
                    profile_name=v.profile_name,
                    clue_steps_max=v.clue_steps_max,
                    final_mult=v.final_mult,
                    snipe_p=v.snipe_p,
                    buy_p=v.buy_p,
                    spent_est=v.spent_est,
                    clues_won=v.clues_won,
                    known_clue_count=v.known_clue_count,
                    free_clues_used=v.free_clues_used,
                    sniped_rounds=list(v.sniped_rounds),
                    final_bid=v.final_bid,
                    final_bids_made=v.final_bids_made,
                )
                for k, v in self.seats.items()
            },
            round_num=self.round_num,
            phase=self.phase,
            sunk_cost=self.sunk_cost,
            clue_spend=self.clue_spend,
            snipe_cost=self.snipe_cost,
            known_dims={k: set(v) for k, v in self.known_dims.items()},
            known_total_items=self.known_total_items,
            known_quality_counts=dict(self.known_quality_counts),
            known_category_totals=dict(self.known_category_totals),
            known_highest_quality=self.known_highest_quality,
            exhausted_qualities=list(self.exhausted_qualities),
            exhausted_categories=list(self.exhausted_categories),
            ref_min=self.ref_min,
            ref_max=self.ref_max,
            offers=list(self.offers),
            events=list(self.events),
            snipe_triggered_by=self.snipe_triggered_by,
            final_bids_left=self.final_bids_left,
            final_top=self.final_top,
            final_leader_seat=self.final_leader_seat,
            opp_caps=dict(self.opp_caps),
            done=self.done,
            info=dict(self.info),
        )


def _pack_items_to_board(
    items: List[Item],
    rng: random.Random,
) -> Dict[int, Tuple[int, int, int, int]]:
    """Deterministically pack sampled items onto a 10x12 grid."""
    occ = [[False] * 12 for _ in range(10)]
    boxes: Dict[int, Tuple[int, int, int, int]] = {}
    order = sorted(
        range(len(items)),
        key=lambda idx: (-items[idx].occupied_cells, -items[idx].rows, idx),
    )
    for idx in order:
        it = items[idx]
        rh = max(1, min(10, int(it.rows)))
        cw = max(1, min(12, int(it.cols)))
        candidates: List[Tuple[int, int]] = []
        for r in range(10 - rh + 1):
            for c in range(12 - cw + 1):
                if all(not occ[rr][cc] for rr in range(r, r + rh) for cc in range(c, c + cw)):
                    candidates.append((r, c))
        if candidates:
            r0, c0 = rng.choice(candidates)
            for rr in range(r0, r0 + rh):
                for cc in range(c0, c0 + cw):
                    occ[rr][cc] = True
            boxes[idx] = (r0, c0, r0 + rh - 1, c0 + cw - 1)
            continue
        # Fallback: first free single cell if tight packing overflows
        placed = False
        for r in range(10):
            for c in range(12):
                if not occ[r][c]:
                    occ[r][c] = True
                    boxes[idx] = (r, c, r, c)
                    placed = True
                    break
            if placed:
                break
    return boxes


def dividend_25(winner_all_in: int, true_value: int) -> int:
    return int(math.floor(0.25 * max(0.0, float(winner_all_in) - float(true_value))))


def bucketize(value: float, ref_min: int, ref_max: int) -> int:
    span = max(1.0, float(ref_max) - float(ref_min))
    pos = (float(value) - float(ref_min)) / span
    return int(max(0, min(9, math.floor(pos * 10.0))))


def encode_snapshot_v2(snap: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy encoder keeping (1, 1, 64) + (1, 3, 16) 100% compatible with jev_inference.py."""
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
    phase = str(snap.get("phase") or "")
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

    # 4) Public board summary (10)
    bs = snap.get("board_summary") or {}
    s[idx] = float(bs.get("items_detected") or 0) / 36.0
    s[idx + 1] = float(bs.get("solid_items") or 0) / 36.0
    s[idx + 2] = float(bs.get("dashed_items") or 0) / 36.0
    s[idx + 3] = float(bs.get("total_cells") or 0) / 120.0
    bq = bs.get("by_quality") or {}
    for qi, qname in enumerate(("C", "B", "A", "S", "Z")):
        s[idx + 4 + qi] = float(bq.get(qname) or 0) / 20.0
    s[idx + 9] = float(len(bs.get("exhausted_qualities") or [])) / 5.0
    idx += 10

    # 5) Seat characters & behavior (4 * 5 = 20)
    seat_chars = list(snap.get("seat_characters") or [])
    beh_map = {int(r.get("seat") or 0): r for r in (snap.get("players_behavior") or [])}
    for seat in range(1, 5):
        cslug = seat_chars[seat - 1] if seat - 1 < len(seat_chars) else None
        cid = (CHARS.index(cslug) + 1) / len(CHARS) if cslug in CHARS else 0.0
        b = beh_map.get(seat) or {}
        s[idx] = cid
        s[idx + 1] = min(5.0, float(b.get("spent_est") or 0) / scale)
        s[idx + 2] = float(b.get("clues_won") or 0) / 10.0
        s[idx + 3] = float(b.get("known_clue_count") or 0) / 10.0
        s[idx + 4] = float(len(b.get("sniped_rounds") or [])) / 4.0
        idx += 5

    # 6) Recent event stream + known value + final auction state (10)
    evs = list(snap.get("recent_events") or [])
    s[idx] = min(1.0, len(evs) / 20.0)
    denom = max(1, len(evs))
    for ei, etype in enumerate(EVENT_TYPES):
        s[idx + 1 + ei] = sum(1 for ev in evs if ev.get("event_type") == etype) / denom
    s[idx + 7] = sum(1 for ev in evs if ev.get("is_self")) / denom
    s[idx + 8] = min(5.0, float(bs.get("known_value") or 0) / scale)
    s[idx + 9] = float(bs.get("full_info_items") or 0) / 36.0
    idx += 10  # idx is now 54

    # 6b) v5 Zero-cost spare slots state_vec[54:64] from models.py board_summary
    grey_big = float(bs.get("grey_big_items") or 0)
    items_det = float(bs.get("items_detected") or 0)
    solid_it = float(bs.get("solid_items") or 0)
    full_it = float(bs.get("full_info_items") or 0)
    tot_it = float(bs.get("total_items") or 0)
    tot_cells = float(bs.get("total_cells") or 108.0)
    det_cells = float(bs.get("detected_cells") or (items_det * 3.5))
    by_cat = bs.get("by_category") or {}
    ex_cat = bs.get("exhausted_categories") or []
    by_csz = bs.get("by_cell_size") or {}
    mid_ref = max(1.0, 0.5 * (rmin + rmax)) if (rmin + rmax) > 0 else 1e6
    rel_uncert = min(3.0, (rmax - rmin) / mid_ref) if rmax > rmin else 1.0
    known_ratio = min(2.0, float(bs.get("known_value") or 0) / mid_ref)
    hi_q_cnt = float(bq.get("S") or 0) + float(bq.get("Z") or 0)

    s[54] = min(2.0, grey_big / 15.0)
    s[55] = (
        max(0.0, (tot_it - items_det) / 30.0)
        if tot_it > 0
        else max(0.0, (108.0 - det_cells) / 108.0)
    )
    s[56] = max(0.0, (max(tot_cells, 100.0) - det_cells) / 120.0)
    s[57] = min(1.0, len(by_cat) / 10.0)
    s[58] = min(1.0, len(ex_cat) / 10.0)
    s[59] = min(1.0, hi_q_cnt / max(1.0, solid_it))
    s[60] = rel_uncert
    s[61] = known_ratio
    s[62] = max(0.0, (items_det - full_it) / 30.0)
    s[63] = min(1.0, sum(float(v) for v in by_csz.values()) / 25.0)

    # 7) Right-side clue offers -> parallel query vectors (3, 16)
    _Q_TIER = {"Z": 1.0, "S": 0.85, "A": 0.65, "B": 0.45, "C": 0.20}
    _HI_CATS = {"珠宝饰品", "古董珍玩", "收藏纪念", "3", "4", "5"}
    q = np.zeros((3, 16), dtype=np.float32)
    for ci, offer in enumerate(list(snap.get("clue_offers") or [])[:3]):
        q[ci, 0] = 1.0
        q[ci, 1] = float(offer.get("card_index") or (ci + 1)) / 3.0
        q[ci, 2] = 1.0 if offer.get("offer_type") == "auction" else 0.0
        q[ci, 3] = float(offer.get("quality") or 0) / 6.0  # 1*..6*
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

        # v5 Spare dims 14 & 15: target_value value-tier + board-gap match score
        tval = str(offer.get("target_value") or "").strip()
        if tval in _Q_TIER:
            tier_score = _Q_TIER[tval]
        elif sc in ("highest_quality", "highest_value"):
            tier_score = 0.95
        elif sc == "max_cells":
            tier_score = 0.85
        elif tval in _HI_CATS:
            tier_score = 0.75
        elif sc == "specific_category":
            tier_score = 0.45
        else:
            tier_score = 0.50
        if any(d in rdims for d in AGG_DIMS):
            tier_score = min(1.0, tier_score + 0.10)
        q[ci, 14] = float(tier_score)

        is_locked = bool(offer.get("locked") or offer.get("purchased"))
        if is_locked:
            gap_match = -1.0
        elif (("quality" in rdims) or ("full" in rdims)) and grey_big > 0:
            gap_match = 1.0
        elif ("outline" in rdims) and s[56] > 0.25:
            gap_match = 0.80
        elif any(d in rdims for d in AGG_DIMS) and rel_uncert > 0.35:
            gap_match = 0.65
        else:
            gap_match = 0.20
        q[ci, 15] = float(gap_match)

    return s[None, None, :], q[None, :, :]


class SimEngineV2:
    def __init__(self, catalog: Catalog, sim_cfg: Dict[str, Any]) -> None:
        self.catalog = catalog
        self.sim_cfg = sim_cfg
        self.rt: Runtime = None  # type: ignore[assignment]

    def _sample_star(
        self, rng: random.Random, pool_name: str, jitter: float = 0.0
    ) -> int:
        raw = self.sim_cfg["star_weights"][pool_name]
        stars = [int(k) for k, v in raw.items() if float(v) > 0]
        weights = [float(raw[str(k)]) for k in stars]
        if jitter > 0.0:
            weights = [
                max(0.005, w * rng.uniform(1.0 - jitter, 1.0 + jitter)) for w in weights
            ]
        return rng.choices(stars, weights=weights, k=1)[0]

    def _make_card(
        self,
        rng: random.Random,
        card_index: int,
        offer_type: str,
        pool_name: str,
        dr_noise: float,
    ) -> ClueCard:
        stars = self._sample_star(rng, pool_name, jitter=dr_noise)
        icon, scope, dims, count, fixed_t = rng.choice(CLUE_TEMPLATES[stars])
        tval = fixed_t
        if tval is None:
            if scope == "specific_category":
                tval = str(rng.randint(1, 6))
            elif scope == "specific_size":
                tval = str(rng.choice([1, 2, 4, 6]))
            elif scope == "specific_quality":
                tval = rng.choice(["C", "B", "A", "S", "Z"])
        vcfg = self.rt.venue_cfg
        if offer_type == "buy":
            price = int(vcfg["clue_buy_cost"])
            cur_bid = 0
        elif offer_type == "auction":
            price = int(vcfg["auction_start_by_star"][str(stars)])
            cur_bid = price
        else:
            price = 0
            cur_bid = 0
        return ClueCard(
            card_index=card_index,
            offer_type=offer_type,
            stars=stars,
            icon=icon,
            target_scope=scope,
            target_value=tval,
            reveal_count=count,
            reveal_dims=list(dims),
            price=price,
            current_bid=cur_bid,
        )

    def reset(
        self,
        *,
        venue: str = "fuhao",
        seed: int = 7,
        ood_mode: bool = False,
        seat_chars: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        rng = random.Random(int(seed))
        self.catalog.set_venue(venue)
        vcfg = self.sim_cfg["venues"][venue]
        items = self.catalog.sample_board(rng, self.sim_cfg["board"])
        true_value = sum(it.value for it in items)

        chars = (
            [canonical_slug(c) or c for c in seat_chars]
            if seat_chars
            else [rng.choice(CHARS) for _ in range(4)]
        )
        prof_dict = self.sim_cfg[
            "opponent_profiles_ood" if ood_mode else "opponent_profiles_id"
        ]
        pnames = list(prof_dict.keys())
        pweights = [float(prof_dict[k]["weight"]) for k in pnames]
        dr = self.sim_cfg.get("domain_randomization") or {}
        dr_on = bool(dr.get("enabled", True))
        fm_jit = float(dr.get("final_mult_jitter", 0.15)) if dr_on else 0.0
        sp_jit = float(dr.get("snipe_p_jitter", 0.08)) if dr_on else 0.0

        seats: Dict[int, SeatState] = {}
        for seat in range(1, 5):
            pname = rng.choices(pnames, weights=pweights, k=1)[0]
            p = prof_dict[pname]
            seats[seat] = SeatState(
                seat=seat,
                slug=chars[seat - 1],
                profile_name=pname,
                clue_steps_max=int(p["clue_steps_max"]),
                final_mult=max(
                    0.45, float(p["final_mult"]) + rng.uniform(-fm_jit, fm_jit)
                ),
                snipe_p=min(
                    0.80, max(0.01, float(p["snipe_p"]) + rng.uniform(-sp_jit, sp_jit))
                ),
                buy_p=float(p["buy_p"]),
            )

        self.rt = Runtime(
            rng=rng,
            venue=venue,
            venue_cfg=vcfg,
            sim_cfg=self.sim_cfg,
            items=items,
            true_value=true_value,
            item_boxes=_pack_items_to_board(items, rng),
            seats=seats,
        )
        self._recompute_ref_interval()
        self._enter_round(1)
        return self.snapshot()

    def _emit(
        self,
        event_type: str,
        seat: int,
        cost: int = 0,
        card_index: Optional[int] = None,
        target_bid: Optional[int] = None,
    ) -> None:
        self.rt.events.append(
            {
                "round_num": self.rt.round_num,
                "phase": self.rt.phase,
                "seat": seat,
                "character_slug": self.rt.seats[seat].slug,
                "event_type": event_type,
                "card_index": card_index,
                "cost_delta": int(cost),
                "target_bid": target_bid,
                "is_self": seat == 1,
            }
        )
        st = self.rt.seats[seat]
        if cost:
            st.spent_est += int(cost)
        if event_type in ("buy_clue", "snipe_rush"):
            st.clues_won += 1
            st.known_clue_count += 1
        elif event_type == "bid_clue":
            st.known_clue_count += 1

    def _reveal_card_to_self(self, card: ClueCard, extra_full: int = 0) -> None:
        items = self.rt.items
        dims = set(card.reveal_dims)
        scope = card.target_scope
        tval = card.target_value
        cnt = int(card.reveal_count)

        # Aggregate clues (count / total_value / avg_value / total_cells / highest_quality)
        if scope == "all_items" and "count" in dims:
            self.rt.known_total_items = len(items)
        elif scope == "highest_quality" and dims == {"quality"}:
            self.rt.known_highest_quality = max(it.quality for it in items)
        elif scope == "specific_quality" and tval in ("C", "B", "A", "S", "Z"):
            q_id = {"C": 1, "B": 2, "A": 3, "S": 4, "Z": 5}[tval]
            if "count" in dims:
                self.rt.known_quality_counts[q_id] = sum(
                    1 for it in items if it.quality == q_id
                )
            elif "outline" in dims:
                for i, it in enumerate(items):
                    if it.quality == q_id:
                        self.rt.known_dims.setdefault(i, set()).update(
                            {"outline", "quality"}
                        )
                if q_id not in self.rt.exhausted_qualities:
                    self.rt.exhausted_qualities.append(q_id)
        elif scope == "specific_category" and tval and tval.isdigit():
            c_id = int(tval)
            if "total_value" in dims:
                self.rt.known_category_totals[c_id] = sum(
                    it.value for it in items if it.category_id == c_id
                )
            elif "outline" in dims:
                for i, it in enumerate(items):
                    if it.category_id == c_id:
                        self.rt.known_dims.setdefault(i, set()).update(
                            {"outline", "category"}
                        )
                if c_id not in self.rt.exhausted_categories:
                    self.rt.exhausted_categories.append(c_id)
        elif scope == "random_category":
            c_pick = self.rt.rng.randint(1, 6)
            for i, it in enumerate(items):
                if it.category_id == c_pick:
                    s = self.rt.known_dims.setdefault(i, set())
                    if "full" in dims:
                        s.update({"full", "outline", "quality", "category"})
                    else:
                        s.update({"quality", "category"})
        else:
            # Item-targeted reveals (zero quality leakage: only add dims actually granted!)
            all_idx = list(range(len(items)))
            if scope == "highest_quality":
                max_q = max(it.quality for it in items)
                cands = [i for i in all_idx if items[i].quality == max_q]
            elif scope == "highest_value":
                max_v = max(it.value for it in items)
                cands = [i for i in all_idx if items[i].value == max_v]
            elif scope == "max_cells":
                max_c = max(it.occupied_cells for it in items)
                cands = [i for i in all_idx if items[i].occupied_cells == max_c]
            else:
                cands = all_idx
            self.rt.rng.shuffle(cands)
            chosen = cands[: max(1, cnt)]
            for i in chosen:
                s = self.rt.known_dims.setdefault(i, set())
                if "full" in dims:
                    s.update({"full", "outline", "quality", "category"})
                else:
                    s.update(
                        dims & {"outline", "quality", "category", "cell_size", "value"}
                    )

        if extra_full > 0:
            not_full = [
                i
                for i in range(len(items))
                if "full" not in self.rt.known_dims.get(i, set())
            ]
            self.rt.rng.shuffle(not_full)
            for i in not_full[:extra_full]:
                self.rt.known_dims.setdefault(i, set()).update(
                    {"full", "outline", "quality", "category"}
                )

        self._recompute_ref_interval()

    def _recompute_ref_interval(self) -> None:
        """Strictly observable [ref_min, ref_max] without leaking unrevealed item qualities."""
        items = self.rt.items
        cat_vals = sorted(it.value for it in self.catalog.items)
        q25 = cat_vals[int(0.25 * (len(cat_vals) - 1))]
        q75 = cat_vals[int(0.75 * (len(cat_vals) - 1))]
        lo, hi = 0.0, 0.0
        for i, it in enumerate(items):
            kd = self.rt.known_dims.get(i, set())
            if "full" in kd or "value" in kd:
                lo += it.value
                hi += it.value
            elif "quality" in kd:
                qv = self.catalog._by_quality.get(it.quality) or [q25, q75]
                lo += min(qv)
                hi += max(qv)
            elif "outline" in kd:
                cv = self.catalog._by_cells.get(it.occupied_cells) or [q25, q75]
                lo += min(cv)
                hi += max(cv)
            elif "category" in kd:
                catv = self.catalog._by_category.get(it.category_id) or [q25, q75]
                lo += min(catv)
                hi += max(catv)
            else:
                lo += q25 * 0.6
                hi += q75 * 1.4
        # Tighten with known category totals and Z-tier count if revealed
        known_cat_sum = sum(self.rt.known_category_totals.values())
        if known_cat_sum > 0:
            lo = max(lo, float(known_cat_sum))
        if 5 in self.rt.known_quality_counts:
            z_cnt = self.rt.known_quality_counts[5]
            zv = self.catalog._by_quality.get(5) or [500_000]
            lo = max(lo, z_cnt * min(zv))
            if z_cnt == 0:
                hi = min(hi, float(self.rt.venue_cfg["recommended_capital"]) * 1.15)
        self.rt.ref_min = max(int(self.rt.venue_cfg["final_min_bid"]), int(lo))
        self.rt.ref_max = max(self.rt.ref_min + 50_000, int(hi))

    def _apply_round_start_passives(self, round_num: int) -> None:
        slug = self.rt.seats[1].slug
        items = self.rt.items
        if slug == "kafka" and round_num == 1:
            self.rt.known_quality_counts[5] = sum(1 for it in items if it.quality == 5)
            self._recompute_ref_interval()
        elif slug == "miyabi" and round_num in (1, 2, 3):
            q_id = round_num  # R1=C, R2=B, R3=A
            for i, it in enumerate(items):
                if it.quality == q_id:
                    self.rt.known_dims.setdefault(i, set()).update(
                        {"outline", "quality"}
                    )
            if q_id not in self.rt.exhausted_qualities:
                self.rt.exhausted_qualities.append(q_id)
            self._recompute_ref_interval()
        elif slug == "lemier" and round_num == 4:
            for i in range(len(items)):
                self.rt.known_dims.setdefault(i, set()).add("quality")
            self.rt.exhausted_qualities = [1, 2, 3, 4, 5]
            self._recompute_ref_interval()
        elif slug == "yeshunguang" and round_num in (1, 2, 3):
            rem = [c for c in range(1, 7) if c not in self.rt.exhausted_categories]
            if rem:
                c_pick = self.rt.rng.choice(rem)
                for i, it in enumerate(items):
                    if it.category_id == c_pick:
                        self.rt.known_dims.setdefault(i, set()).update(
                            {"outline", "quality", "category"}
                        )
                self.rt.exhausted_categories.append(c_pick)
                self._recompute_ref_interval()
        elif slug == "nangongyu" and round_num == 1:
            for c_id in (3, 5):
                for i, it in enumerate(items):
                    if it.category_id == c_id:
                        self.rt.known_dims.setdefault(i, set()).update(
                            {"outline", "category"}
                        )
                if c_id not in self.rt.exhausted_categories:
                    self.rt.exhausted_categories.append(c_id)
            self._recompute_ref_interval()

    def _enter_round(self, round_num: int) -> None:
        self.rt.round_num = round_num
        self.rt.phase = "线索购买"
        self.rt.snipe_triggered_by = None
        self._apply_round_start_passives(round_num)
        dr = self.sim_cfg.get("domain_randomization") or {}
        dr_noise = (
            float(dr.get("star_weight_dirichlet_noise", 0.0))
            if dr.get("enabled", True)
            else 0.0
        )
        pool = "buy_wanzhou" if self.rt.seats[1].slug == "wanzhou" else "buy_default"
        self.rt.offers = [
            self._make_card(self.rt.rng, i, "buy", pool, dr_noise) for i in range(1, 4)
        ]

        # Opponents decide personal buy (and in R2~R4 may trigger snipe during buy phase!)
        for seat in (2, 3, 4):
            st = self.rt.seats[seat]
            if self.rt.rng.random() < st.buy_p:
                cost = (
                    0
                    if (st.slug == "pelios" and st.free_clues_used < 3)
                    else int(self.rt.venue_cfg["clue_buy_cost"])
                )
                if cost == 0 and st.slug == "pelios":
                    st.free_clues_used += 1
                self._emit("buy_clue", seat, cost=cost, card_index=1)
            # True rule: R1 snipe is LOCKED; R2~R4 opponent may trigger snipe (does NOT interrupt 1P buy!)
            if round_num >= 2 and self.rt.snipe_triggered_by is None:
                ch = st.snipe_p + (0.18 if st.slug == "fioni" else 0.0)
                if self.rt.rng.random() < ch:
                    scost = int(
                        self.rt.venue_cfg["early_bid_costs"].get(str(round_num), 0)
                    )
                    self.rt.snipe_triggered_by = seat
                    st.sniped_rounds.append(round_num)
                    self._emit("snipe_rush", seat, cost=scost, target_bid=scost)

    def _enter_public_then_auction(self) -> None:
        # If someone triggered snipe during this round's buy phase, skip public & auction -> go to snipe -> final!
        if self.rt.snipe_triggered_by is not None:
            self.rt.phase = "抢拍阶段"
            if self.rt.snipe_triggered_by == 1:
                hidden = self._make_card(self.rt.rng, 1, "snipe", "snipe_hidden", 0.0)
                self._reveal_card_to_self(
                    hidden, extra_full=2 if self.rt.seats[1].slug == "fioni" else 0
                )
            self._enter_final()
            return

        # Stage B: Public Clue (GIVEN, shared by all players!)
        self.rt.phase = "公共线索"
        pub = self._make_card(self.rt.rng, 1, "public", "public", 0.0)
        self._reveal_card_to_self(pub)
        for seat in (1, 2, 3, 4):
            self.rt.seats[seat].known_clue_count += 1

        # Stage C: Clue Auction (BID, 3 parallel cards with star-tiered start prices!)
        self.rt.phase = "线索拍卖"
        pool = "auction_r4" if self.rt.round_num >= 4 else "auction_r1_r3"
        dr = self.sim_cfg.get("domain_randomization") or {}
        dr_noise = (
            float(dr.get("star_weight_dirichlet_noise", 0.0))
            if dr.get("enabled", True)
            else 0.0
        )
        self.rt.offers = [
            self._make_card(self.rt.rng, i, "auction", pool, dr_noise)
            for i in range(1, 4)
        ]

    def _enter_final(self) -> None:
        self.rt.round_num = 5
        self.rt.phase = "最终拍卖"
        self.rt.offers = []
        self.rt.final_bids_left = 5
        # True opponents anchor on noisy perception of true_value * final_mult within venue overpay range
        lo_m, hi_m = self.rt.venue_cfg.get("opp_overpay_range", [0.75, 1.20])
        caps: Dict[int, int] = {}
        for seat in (2, 3, 4):
            st = self.rt.seats[seat]
            # Opponents with more clues have tighter perception around true_value
            noise = max(0.08, 0.28 - 0.025 * st.known_clue_count)
            perceived = self.rt.true_value * self.rt.rng.uniform(
                1.0 - noise, 1.0 + noise
            )
            mult = min(hi_m, max(lo_m, st.final_mult))
            caps[seat] = int(perceived * mult)
        self.rt.opp_caps = caps

        min_open = int(self.rt.venue_cfg["final_min_bid"])
        eager = [s for s, c in caps.items() if c >= min_open]
        if eager:
            opener = self.rt.rng.choice(eager)
            self.rt.final_top = min_open
            self.rt.final_leader_seat = opener
            self.rt.seats[opener].final_bid = min_open
            self.rt.seats[opener].final_bids_made += 1
            self._emit("final_bid", opener, cost=0, target_bid=min_open)
        else:
            self.rt.final_top = 0
            self.rt.final_leader_seat = None

    def _run_opponent_final_bidding(self) -> None:
        """Let opponents bid against each other up to second-highest cap (even when 1P passes)."""
        steps = list(self.rt.venue_cfg["positive_steps"])
        min_open = int(self.rt.venue_cfg["final_min_bid"])
        for _ in range(15):
            cur = self.rt.final_top
            leader = self.rt.final_leader_seat
            contenders = [
                s
                for s in (2, 3, 4)
                if s != leader
                and self.rt.seats[s].final_bids_made < 5
                and self.rt.opp_caps.get(s, 0)
                >= (cur + steps[0] if cur > 0 else min_open)
            ]
            if not contenders:
                break
            actor = self.rt.rng.choice(contenders)
            if cur == 0:
                new_bid = min_open
            else:
                # Choose large step if far below cap, else small step
                if (
                    len(steps) > 1
                    and self.rt.opp_caps[actor] >= cur + steps[1] * 1.25
                    and self.rt.rng.random() < 0.45
                ):
                    new_bid = cur + steps[1]
                else:
                    new_bid = cur + steps[0]
            self.rt.final_top = new_bid
            self.rt.final_leader_seat = actor
            self.rt.seats[actor].final_bid = new_bid
            self.rt.seats[actor].final_bids_made += 1
            self._emit("final_bid", actor, cost=0, target_bid=new_bid)

    def step(
        self, action: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], bool, Dict[str, Any]]:
        if self.rt.done:
            return self.snapshot(), True, dict(self.rt.info)
        kind = str(action.get("type", "pass"))
        if self.rt.phase == "线索购买":
            if kind == "buy":
                cid = int(action.get("card_index") or 1)
                card = next(
                    (c for c in self.rt.offers if c.card_index == cid),
                    self.rt.offers[0],
                )
                st1 = self.rt.seats[1]
                cost = (
                    0
                    if (st1.slug == "pelios" and st1.free_clues_used < 3)
                    else card.price
                )
                if cost == 0 and st1.slug == "pelios":
                    st1.free_clues_used += 1
                self.rt.clue_spend += cost
                self.rt.sunk_cost += cost
                self._emit("buy_clue", 1, cost=cost, card_index=card.card_index)
                self._reveal_card_to_self(card)
                # Vivian passive: R2/R3 steal 1 opponent clue after personal buy
                if st1.slug == "vivian" and self.rt.round_num in (2, 3):
                    stolen = self._make_card(self.rt.rng, 1, "buy", "buy_default", 0.0)
                    self._reveal_card_to_self(stolen)
            elif (
                kind == "snipe"
                and self.rt.round_num >= 2
                and self.rt.snipe_triggered_by is None
            ):
                scost = int(
                    self.rt.venue_cfg["early_bid_costs"].get(str(self.rt.round_num), 0)
                )
                self.rt.snipe_cost += scost
                self.rt.sunk_cost += scost
                self.rt.snipe_triggered_by = 1
                self.rt.seats[1].sniped_rounds.append(self.rt.round_num)
                self._emit("snipe_rush", 1, cost=scost, target_bid=scost)
            else:
                self._emit("pass", 1, cost=0)
            self._enter_public_then_auction()
        elif self.rt.phase == "线索拍卖":
            if kind == "bid_step" and self.rt.offers:
                cid = int(action.get("card_index") or 1)
                card = next(
                    (c for c in self.rt.offers if c.card_index == cid),
                    self.rt.offers[0],
                )
                step_sz = card.price  # True rule: bid step == star-tiered start price!
                # Realistic opponent max willingness: 0..clue_steps_max steps above start
                opp_max_bids = []
                for seat in (2, 3, 4):
                    st = self.rt.seats[seat]
                    if self.rt.rng.random() < (0.20 + 0.10 * card.stars):
                        n_steps = self.rt.rng.randint(0, max(1, st.clue_steps_max))
                        opp_max_bids.append((seat, card.price + n_steps * step_sz))
                best_opp_seat, best_opp_bid = (
                    max(opp_max_bids, key=lambda x: x[1]) if opp_max_bids else (None, 0)
                )
                my_cap = int(action.get("amount") or (card.price + 2 * step_sz))
                if (
                    my_cap >= best_opp_bid + (step_sz if best_opp_bid > 0 else 0)
                    and my_cap >= card.price
                ):
                    pay = (
                        max(card.price, best_opp_bid + step_sz)
                        if best_opp_bid > 0
                        else card.price
                    )
                    self.rt.clue_spend += pay
                    self.rt.sunk_cost += pay
                    self._emit(
                        "buy_clue",
                        1,
                        cost=pay,
                        card_index=card.card_index,
                        target_bid=pay,
                    )
                    bonus = 2 if self.rt.seats[1].slug == "severian" else 0
                    self._reveal_card_to_self(card, extra_full=bonus)
                elif best_opp_seat is not None:
                    self._emit(
                        "bid_clue",
                        best_opp_seat,
                        cost=best_opp_bid,
                        card_index=card.card_index,
                        target_bid=best_opp_bid,
                    )
            else:
                self._emit("pass", 1, cost=0)
            if self.rt.round_num >= 4:
                self._enter_final()
            else:
                self._enter_round(self.rt.round_num + 1)
        elif self.rt.phase == "最终拍卖":
            steps = list(self.rt.venue_cfg["positive_steps"])
            min_open = int(self.rt.venue_cfg["final_min_bid"])
            if kind == "final_bid" and self.rt.final_bids_left > 0:
                min_legal = (
                    self.rt.final_top + steps[0] if self.rt.final_top > 0 else min_open
                )
                amt = max(min_legal, int(action.get("amount") or min_legal))
                self.rt.final_top = amt
                self.rt.final_leader_seat = 1
                self.rt.seats[1].final_bid = amt
                self.rt.seats[1].final_bids_made += 1
                self.rt.final_bids_left -= 1
                self._emit("final_bid", 1, cost=0, target_bid=amt)
                # One opponent counter-bid step if any opponent cap exceeds amt
                contenders = [
                    s
                    for s in (2, 3, 4)
                    if self.rt.seats[s].final_bids_made < 5
                    and self.rt.opp_caps.get(s, 0) >= amt + steps[0]
                ]
                if contenders:
                    actor = self.rt.rng.choice(contenders)
                    new_top = amt + steps[0]
                    self.rt.final_top = new_top
                    self.rt.final_leader_seat = actor
                    self.rt.seats[actor].final_bid = new_top
                    self.rt.seats[actor].final_bids_made += 1
                    self._emit("final_bid", actor, cost=0, target_bid=new_top)
                else:
                    self._settle()
                    return self.snapshot(), True, dict(self.rt.info)
                if self.rt.final_bids_left <= 0:
                    self._run_opponent_final_bidding()
                    self._settle()
            else:
                self._emit("pass", 1, cost=0)
                self._run_opponent_final_bidding()
                self._settle()
        return self.snapshot(), self.rt.done, dict(self.rt.info)

    def _settle(self) -> None:
        if self.rt.done:
            return
        self.rt.phase = "结算"
        entry = int(self.rt.venue_cfg["entry_fee"])
        winner = self.rt.final_leader_seat
        nets: Dict[int, int] = {}
        if winner is None:
            for s in (1, 2, 3, 4):
                nets[s] = -(entry + self.rt.seats[s].spent_est)
            winner_all_in = 0
            payout = 0
        else:
            w_st = self.rt.seats[winner]
            winner_all_in = entry + w_st.spent_est + self.rt.final_top
            w_net = self.rt.true_value - winner_all_in
            payout = dividend_25(
                winner_all_in, self.rt.true_value
            )  # >0 iff winner lost money
            for s in (1, 2, 3, 4):
                st = self.rt.seats[s]
                if s == winner:
                    nets[s] = w_net
                else:
                    # True rule: ONLY losing seats with >= 1 final bid receive 25% loss dividend!
                    div = payout if st.final_bids_made > 0 else 0
                    nets[s] = div - (entry + st.spent_est)
        self.rt.done = True
        self.rt.info = {
            "winner_seat": winner,
            "true_value": self.rt.true_value,
            "winner_all_in": winner_all_in,
            "final_top": self.rt.final_top,
            "dividend_per_bidder": payout,
            "nets": {str(k): int(v) for k, v in nets.items()},
            "self_net": int(nets[1]),
            "snipe_happened": self.rt.snipe_triggered_by is not None,
        }

    def snapshot(self) -> Dict[str, Any]:
        by_q: Dict[str, int] = {}
        by_c: Dict[str, int] = {}
        known_val = 0
        solid = 0
        dashed = 0
        grey_big = 0
        full_cnt = 0
        detected_cells = 0
        by_cell_size: Dict[str, int] = {}
        board_grid: List[List[int]] = [[0] * 12 for _ in range(10)]
        for i, it in enumerate(self.rt.items):
            kd = self.rt.known_dims.get(i, set())
            if not kd:
                continue
            detected_cells += it.occupied_cells
            has_outline = ("outline" in kd) or ("full" in kd)
            if not has_outline:
                code = 1
            elif "full" in kd:
                code = 7 + max(1, min(5, int(it.quality)))
            elif "quality" in kd:
                code = 2 + max(1, min(5, int(it.quality)))
            else:
                code = 2
            box = self.rt.item_boxes.get(i)
            if box is not None:
                r0, c0, r1, c1 = box
                if not has_outline:
                    board_grid[r0][c0] = max(board_grid[r0][c0], code)
                else:
                    for rr in range(r0, r1 + 1):
                        for cc in range(c0, c1 + 1):
                            if code > board_grid[rr][cc]:
                                board_grid[rr][cc] = code
            if "outline" in kd or "full" in kd:
                solid += 1
                if (
                    ("quality" not in kd)
                    and ("full" not in kd)
                    and it.occupied_cells > 1
                ):
                    grey_big += 1
            else:
                dashed += 1
            if "full" in kd:
                full_cnt += 1
                known_val += it.value
            if "quality" in kd:
                qn = QUALITY_LABELS[it.quality]
                by_q[qn] = by_q.get(qn, 0) + 1
            if "category" in kd:
                cn = CATEGORY_NAMES[it.category_id]
                by_c[cn] = by_c.get(cn, 0) + 1
            if "cell_size" in kd or "outline" in kd or "full" in kd:
                ck = str(it.occupied_cells)
                by_cell_size[ck] = by_cell_size.get(ck, 0) + 1
        total_cells = sum(it.occupied_cells for it in self.rt.items)
        span = max(1.0, float(self.rt.ref_max - self.rt.ref_min))
        s2_quantiles = {
            "expected": float(self.rt.ref_min) + 0.50 * span,
            "median": float(self.rt.ref_min) + 0.50 * span,
            "p10": float(self.rt.ref_min) + 0.10 * span,
            "p25": float(self.rt.ref_min) + 0.25 * span,
            "p75": float(self.rt.ref_min) + 0.75 * span,
            "p90": float(self.rt.ref_min) + 0.90 * span,
            "known_expected": float(known_val),
            "unknown_cells": float(max(0, total_cells - detected_cells)),
        }
        return {
            "seat_characters": [self.rt.seats[s].slug for s in (1, 2, 3, 4)],
            "venue": self.rt.venue,
            "round_num": self.rt.round_num,
            "phase": self.rt.phase,
            "sunk_cost": self.rt.sunk_cost,
            "ref_min": self.rt.ref_min,
            "ref_max": self.rt.ref_max,
            "final_top": self.rt.final_top,
            "final_bids_left": self.rt.final_bids_left,
            "board_summary": {
                "items_detected": solid + dashed,
                "solid_items": solid,
                "dashed_items": dashed,
                "grey_big_items": grey_big,
                "full_info_items": full_cnt,
                "known_value": known_val,
                "by_quality": by_q,
                "by_category": by_c,
                "by_cell_size": by_cell_size,
                "exhausted_qualities": list(self.rt.exhausted_qualities),
                "exhausted_categories": list(self.rt.exhausted_categories),
                "total_items": self.rt.known_total_items or len(self.rt.items),
                "total_cells": total_cells,
                "detected_cells": detected_cells,
            },
            "board_grid": board_grid,
            "opponent_posteriors": self._observable_opponent_posteriors(),
            "s2_quantiles": s2_quantiles,
            "players_behavior": [
                {
                    "seat": s,
                    "character_slug": self.rt.seats[s].slug,
                    "spent_est": self.rt.seats[s].spent_est,
                    "clues_won": self.rt.seats[s].clues_won,
                    "known_clue_count": self.rt.seats[s].known_clue_count,
                    "sniped_rounds": list(self.rt.seats[s].sniped_rounds),
                }
                for s in (1, 2, 3, 4)
            ],
            "clue_offers": [c.to_dict() for c in self.rt.offers],
            "recent_events": list(self.rt.events[-40:]),
        }

    def _observable_opponent_posteriors(self) -> Dict[int, Dict[str, float]]:
        """Observable-only P2..P4 style posteriors aligned with policy.py."""
        online_w = min(1.0, max(0.0, (int(self.rt.round_num or 1) - 1) / 3.0))
        rec_cap = float(self.rt.venue_cfg.get("recommended_capital", 4000000))
        out: Dict[int, Dict[str, float]] = {}
        for seat in (2, 3, 4):
            st = self.rt.seats[seat]
            evs = [ev for ev in self.rt.events if int(ev.get("seat") or 0) == seat]
            tot = max(1.0, float(len(evs)))
            bids = sum(
                1 for ev in evs if ev.get("event_type") in ("bid_clue", "lock_clue")
            )
            passes = sum(1 for ev in evs if ev.get("event_type") == "pass")
            snipes = sum(1 for ev in evs if ev.get("event_type") == "snipe_rush")
            finals = sum(1 for ev in evs if ev.get("event_type") == "final_bid")
            spend_p = min(1.0, float(st.spent_est) / max(1.0, rec_cap * 0.5))
            clue_p = min(1.0, float(st.clues_won) / 4.0)
            snipe_p = min(1.0, float(len(st.sniped_rounds)) / 2.0)

            w_agg = 0.33 + online_w * (
                0.55 * (bids / tot)
                + 0.30 * spend_p
                + 0.18 * clue_p
                + 0.22 * min(1.0, float(finals))
            )
            w_div = 0.34 + online_w * (
                0.55 * (passes / tot) + 0.25 * (1.0 - spend_p) + 0.15 * (1.0 - clue_p)
            )
            w_snp = 0.33 + online_w * (
                0.60 * snipe_p + 0.30 * min(1.0, float(snipes)) + 0.20 * min(1.0, float(finals))
            )
            denom = max(1e-6, w_agg + w_div + w_snp)
            out[seat] = {
                "aggressive_bidder": round(w_agg / denom, 4),
                "dividend_camper": round(w_div / denom, 4),
                "stealth_sniper": round(w_snp / denom, 4),
            }
        return out

    def policy_action(self, policy_name: str = "balanced") -> Dict[str, Any]:
        """Mixed rollout policy pool to prevent single-heuristic echo chamber."""
        if self.rt.done:
            return {"type": "pass"}
        if self.rt.phase == "线索购买":
            best = max(
                self.rt.offers,
                key=lambda c: (
                    c.stars * 2
                    + c.reveal_count
                    + (2 if c.icon in ("coin", "calc", "grid") else 0)
                ),
            )
            if (
                policy_name == "aggressive"
                and self.rt.round_num >= 2
                and self.rt.rng.random() < 0.20
            ):
                return {"type": "snipe"}
            buy_prob = {
                "conservative": 0.65,
                "balanced": 0.85,
                "dividend_hunter": 0.70,
                "aggressive": 0.95,
            }.get(policy_name, 0.85)
            return (
                {"type": "buy", "card_index": best.card_index}
                if self.rt.rng.random() < buy_prob
                else {"type": "pass"}
            )
        if self.rt.phase == "线索拍卖":
            best = max(self.rt.offers, key=lambda c: c.stars * 2 + c.reveal_count)
            mult = {
                "conservative": 1,
                "balanced": 2,
                "dividend_hunter": 1,
                "aggressive": 4,
            }.get(policy_name, 2)
            if best.stars >= (4 if policy_name == "conservative" else 3):
                return {
                    "type": "bid_step",
                    "card_index": best.card_index,
                    "amount": best.price * (1 + mult),
                }
            return {"type": "pass"}
        if self.rt.phase == "最终拍卖":
            if self.rt.final_bids_left <= 0:
                return {"type": "pass"}
            steps = list(self.rt.venue_cfg["positive_steps"])
            min_open = int(self.rt.venue_cfg["final_min_bid"])
            next_bid = (
                self.rt.final_top + steps[0] if self.rt.final_top > 0 else min_open
            )
            mid = 0.5 * (self.rt.ref_min + self.rt.ref_max)
            # Dividend hunter: always place at least 1 low bid to unlock 25% loss dividend!
            if policy_name == "dividend_hunter":
                if self.rt.seats[1].final_bids_made == 0 and next_bid <= mid * 0.85:
                    return {"type": "final_bid", "amount": next_bid}
                return {"type": "pass"}
            cap_ratio = {
                "conservative": 0.62,
                "balanced": 0.78,
                "aggressive": 0.95,
            }.get(policy_name, 0.78)
            if next_bid <= mid * cap_ratio:
                return {"type": "final_bid", "amount": next_bid}
            return {"type": "pass"}
        return {"type": "pass"}

    def eval_per_card_counterfactual(self, rollouts: int = 8) -> Dict[str, Any]:
        """CRN (Common Random Numbers) paired counterfactual rollouts.

        Labels `card_pos_probs` as marginal advantage probability relative to PASS:
          p_adv = sigmoid((ev_card - ev_pass) / tau)
        so 0.50 is exact break-even vs PASS, >0.55 is clear positive EV, <0.45 is clear negative EV.
        """
        base_rt = self.rt
        base_seed = base_rt.rng.randint(0, 10**9)
        policies = list(self.sim_cfg.get("rollout_policy_pool") or ["balanced"])
        # Common Random Numbers: lock identical (seed_k, policy_k) across PASS and all 3 cards
        crn_seeds = [base_seed + k * 1009 for k in range(rollouts)]
        crn_pols = [policies[(base_seed + k) % len(policies)] for k in range(rollouts)]

        card_pos = [0.5, 0.5, 0.5]
        card_abs_pos = [0.0, 0.0, 0.0]
        card_snipe = [0.0, 0.0, 0.0]
        card_mask = [0.0, 0.0, 0.0]
        card_ev = [0.0, 0.0, 0.0]
        card_mean_net = [0.0, 0.0, 0.0]
        card_win_probs = [0.0, 0.0, 0.0]
        snipe_ev_delta = 0.0
        snipe_pos_prob = 0.5
        snipe_mean_net = 0.0

        def _rollout_crn(
            act: Dict[str, Any],
        ) -> Tuple[List[float], float, float, float, float]:
            nets, snipes, wins, divs = [], [], [], []
            for k in range(rollouts):
                self.rt = base_rt.fast_clone(random.Random(crn_seeds[k]))
                pol = crn_pols[k]
                self.step(act)
                guard = 0
                while not self.rt.done and guard < 40:
                    self.step(self.policy_action(pol))
                    guard += 1
                s_net = float(self.rt.info.get("self_net", 0.0))
                w_seat = int(self.rt.info.get("winner_seat") or 0)
                nets.append(s_net)
                snipes.append(1.0 if self.rt.info.get("snipe_happened") else 0.0)
                wins.append(1.0 if w_seat == 1 else 0.0)
                divs.append(1.0 if (w_seat != 1 and s_net > 0.0) else 0.0)
            n = max(1, len(nets))
            return (
                nets,
                sum(1 for x in nets if x > 0) / n,
                sum(snipes) / n,
                sum(wins) / n,
                sum(divs) / n,
            )

        def _adv_prob(ev_delta: float, tau: float) -> float:
            z = max(-12.0, min(12.0, float(ev_delta) / max(1.0, float(tau))))
            return 1.0 / (1.0 + math.exp(-z))

        pass_nets, _, _, _, pass_div_prob = _rollout_crn({"type": "pass"})
        pass_ev = sum(pass_nets) / max(1, len(pass_nets))
        rec_cap = float(base_rt.venue_cfg.get("recommended_capital", 4000000))

        if base_rt.phase in ("线索购买", "线索拍卖") and base_rt.offers:
            for ci, offer in enumerate(base_rt.offers[:3]):
                if base_rt.phase == "线索购买":
                    act = {"type": "buy", "card_index": offer.card_index}
                    cost_ref = float(max(1000, offer.price))
                else:
                    act = {
                        "type": "bid_step",
                        "card_index": offer.card_index,
                        "amount": offer.price * 3,
                    }
                    cost_ref = float(max(1000, offer.price * 3))
                nets, abs_pos_p, snp_p, win_p, _ = _rollout_crn(act)
                ev_delta = sum(nets[k] - pass_nets[k] for k in range(rollouts)) / max(
                    1, rollouts
                )
                tau = max(cost_ref * 2.5, rec_cap * 0.004)
                card_pos[ci] = round(_adv_prob(ev_delta, tau), 4)
                card_abs_pos[ci] = round(abs_pos_p, 4)
                card_snipe[ci] = round(snp_p, 4)
                card_mask[ci] = 1.0
                card_ev[ci] = round(ev_delta, 1)
                card_mean_net[ci] = round(sum(nets) / max(1, len(nets)), 1)
                card_win_probs[ci] = round(win_p, 4)
            if base_rt.phase == "线索购买" and base_rt.round_num >= 2:
                s_nets, _, _, _, _ = _rollout_crn({"type": "snipe"})
                snipe_mean_net = sum(s_nets) / max(1, len(s_nets))
                snipe_ev_delta = sum(
                    s_nets[k] - pass_nets[k] for k in range(rollouts)
                ) / max(1, rollouts)
                scost = float(
                    base_rt.venue_cfg.get("early_bid_costs", {}).get(
                        str(base_rt.round_num), 100000
                    )
                )
                snipe_pos_prob = _adv_prob(
                    snipe_ev_delta, max(scost * 0.5, rec_cap * 0.02)
                )
        elif base_rt.phase == "最终拍卖":
            steps = list(base_rt.venue_cfg["positive_steps"])
            min_open = int(base_rt.venue_cfg["final_min_bid"])
            b1 = base_rt.final_top + steps[0] if base_rt.final_top > 0 else min_open
            b2 = (
                base_rt.final_top + (steps[1] if len(steps) > 1 else steps[0] * 2)
                if base_rt.final_top > 0
                else min_open + steps[0]
            )
            tau_final = max(float(steps[0]) * 0.5, rec_cap * 0.04)
            for ci, act in enumerate(
                [
                    {"type": "pass"},
                    {"type": "final_bid", "amount": b1},
                    {"type": "final_bid", "amount": b2},
                ]
            ):
                nets, abs_pos_p, snp_p, win_p, _ = _rollout_crn(act)
                ev_delta = sum(nets[k] - pass_nets[k] for k in range(rollouts)) / max(
                    1, rollouts
                )
                card_pos[ci] = round(_adv_prob(ev_delta, tau_final), 4)
                card_abs_pos[ci] = round(abs_pos_p, 4)
                card_snipe[ci] = round(snp_p, 4)
                card_mask[ci] = 1.0
                card_ev[ci] = round(ev_delta, 1)
                card_mean_net[ci] = round(sum(nets) / max(1, len(nets)), 1)
                card_win_probs[ci] = round(win_p, 4)

        self.rt = base_rt
        return {
            "card_pos_probs": card_pos,
            "card_abs_pos_probs": card_abs_pos,
            "card_snipe_probs": card_snipe,
            "card_mask": card_mask,
            "card_ev_delta": card_ev,
            "card_mean_net": card_mean_net,
            "card_win_probs": card_win_probs,
            "pass_ev": round(pass_ev, 1),
            "pass_dividend_prob": round(pass_div_prob, 4),
            "snipe_ev_delta": round(snipe_ev_delta, 1),
            "snipe_pos_prob": round(snipe_pos_prob, 4),
            "snipe_mean_net": round(snipe_mean_net, 1),
        }


def _worker_chunk(
    args: Tuple[str, str, str, int, int, int, int, bool],
) -> Tuple[List[str], int, float]:
    catalog_s, config_s, venue, start_idx, end_idx, seed, rollouts, ood_mode = args
    sim_cfg = json.loads(Path(config_s).read_text(encoding="utf-8"))
    catalog = Catalog(Path(catalog_s))
    engine = SimEngineV2(catalog, sim_cfg)
    venues = VENUES if venue == "all" else (venue,)
    policies = list(sim_cfg.get("rollout_policy_pool") or ["balanced"])
    lines: List[str] = []
    wins = 0
    total_net = 0.0

    for m_idx in range(start_idx, end_idx):
        m_rng = random.Random(int(seed) + m_idx * 1009)
        v = m_rng.choice(venues)
        snap = engine.reset(venue=v, seed=seed + m_idx * 17, ood_mode=ood_mode)
        traj: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        pol = m_rng.choice(policies)
        guard = 0
        while not engine.rt.done and guard < 40:
            cf = engine.eval_per_card_counterfactual(rollouts=rollouts)
            traj.append((snap, cf))
            act = engine.policy_action(pol)
            snap, _, _ = engine.step(act)
            guard += 1
        info = engine.rt.info
        true_val = int(info.get("true_value", 0))
        opp_top = int(info.get("final_top", 0))
        if info.get("winner_seat") == 1:
            wins += 1
        total_net += float(info.get("self_net", 0.0))

        for step_i, (st_snap, cf) in enumerate(traj):
            rmin = int(st_snap.get("ref_min") or 0)
            rmax = int(st_snap.get("ref_max") or 1)
            row = {
                "match_index": m_idx,
                "step_index": step_i,
                "venue": v,
                "ood_mode": ood_mode,
                "snapshot": st_snap,
                "labels": {
                    "card_pos_probs": cf["card_pos_probs"],
                    "card_snipe_probs": cf["card_snipe_probs"],
                    "card_mask": cf["card_mask"],
                    "card_ev_delta": cf["card_ev_delta"],
                    "card_mean_net": cf["card_mean_net"],
                    "card_win_probs": cf["card_win_probs"],
                    "pass_ev": cf["pass_ev"],
                    "pass_dividend_prob": cf["pass_dividend_prob"],
                    "snipe_ev_delta": cf["snipe_ev_delta"],
                    "snipe_pos_prob": cf["snipe_pos_prob"],
                    "snipe_mean_net": cf["snipe_mean_net"],
                    "score_bucket": bucketize(true_val, rmin, rmax),
                    "choice_bucket": bucketize(opp_top, rmin, rmax),
                    "true_value": true_val,
                    "final_top": opp_top,
                    "self_net": int(info.get("self_net", 0)),
                    "winner_seat": int(info.get("winner_seat") or 0),
                    "snipe_happened": bool(info.get("snipe_happened")),
                },
            }
            lines.append(json.dumps(row, ensure_ascii=False))
    return lines, wins, total_net


def generate_dataset(
    *,
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    out_jsonl: Path = DEFAULT_OUT_PATH,
    num_matches: int = 200,
    venue: str = "all",
    seed: int = 42,
    rollouts: int = 4,
    ood_mode: bool = False,
    workers: int = 0,
) -> Dict[str, Any]:
    n_workers = workers if workers > 0 else max(1, min(12, os.cpu_count() or 1))
    num_matches = int(num_matches)
    n_workers = min(n_workers, max(1, num_matches))

    chunks: List[Tuple[str, str, str, int, int, int, int, bool]] = []
    # Split into fine-grained chunks for balanced load
    n_chunks = max(n_workers * 2, 1) if n_workers > 1 else 1
    step = max(1, (num_matches + n_chunks - 1) // n_chunks)
    for st in range(0, num_matches, step):
        ed = min(num_matches, st + step)
        chunks.append(
            (
                str(catalog_path),
                str(config_path),
                venue,
                st,
                ed,
                int(seed),
                int(rollouts),
                bool(ood_mode),
            )
        )

    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    wins = 0
    total_net = 0.0

    with out_jsonl.open("w", encoding="utf-8", buffering=1024 * 1024) as fh:
        if n_workers == 1:
            for ch in chunks:
                lines, w, net = _worker_chunk(ch)
                if lines:
                    fh.write("\n".join(lines) + "\n")
                    rows_written += len(lines)
                wins += w
                total_net += net
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for lines, w, net in ex.map(_worker_chunk, chunks):
                    if lines:
                        fh.write("\n".join(lines) + "\n")
                        rows_written += len(lines)
                    wins += w
                    total_net += net

    return {
        "matches": num_matches,
        "rows": rows_written,
        "wins": wins,
        "mean_self_net": round(total_net / max(1, num_matches), 1),
        "ood_mode": ood_mode,
        "workers": n_workers,
        "out": str(out_jsonl),
    }


# ---------------------------------------------------------------------------
# Backwards compatibility: tests and downstream tooling still import the legacy
# JevStatePacket engine (``SimConfig`` / ``SimMatchEngine``) from this module.
# The v5 fast simulator above is the canonical CLI entry point; the legacy
# implementation now lives in ``research/sim_selfplay_legacy.py``.
# ---------------------------------------------------------------------------
if __package__ in (None, ""):
    from sim_selfplay_legacy import (
        ALL_CHARACTERS,
        CLUE_DIMS,
        PROFILE_FACTORS,
        SimConfig,
        SimMatchEngine,
        default_candidates,
        load_calibrated_priors,
        run_batch,
    )
else:
    from .sim_selfplay_legacy import (
        ALL_CHARACTERS,
        CLUE_DIMS,
        PROFILE_FACTORS,
        SimConfig,
        SimMatchEngine,
        default_candidates,
        load_calibrated_priors,
        run_batch,
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="ZZZ Auction Self-Play Simulator v2 (Fast Multiprocess)"
    )
    ap.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG_PATH,
        help="JSONL collectible catalog (default: data/bidking_collectibles.json)",
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Simulator config (default: research/sim_config.json)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output JSONL path (default: research/sim_selfplay_out.jsonl)",
    )
    ap.add_argument("--matches", type=int, default=200)
    ap.add_argument(
        "--venue", default="all", choices=["all", "dazhong", "xingui", "fuhao"]
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--ood", action="store_true")
    ap.add_argument("--workers", type=int, default=0, help="0 = auto detect CPU cores")
    args = ap.parse_args()
    summary = generate_dataset(
        catalog_path=args.catalog,
        config_path=args.config,
        out_jsonl=args.out,
        num_matches=args.matches,
        venue=args.venue,
        seed=args.seed,
        rollouts=args.rollouts,
        ood_mode=args.ood,
        workers=args.workers,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
