from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .characters import derive_constraints, get_character
from .models import (
    BoardItem,
    FinalBidState,
    ItemEstimate,
    MatchState,
    PlayerSlot,
    PredictionResult,
)
from .paths import resource_root

DATA_DIR = resource_root() / "data"
DEFAULT_ROI_CONFIG = DATA_DIR / "roi_config.json"

BOARD_ROWS = 10
BOARD_COLS = 12
LARGE_OUTLINE_SHAPES: Tuple[Tuple[int, int], ...] = (
    (2, 3),
    (3, 2),
    (3, 3),
    (3, 4),
    (4, 3),
)
LARGE_OUTLINE_SHAPE_SET = frozenset(LARGE_OUTLINE_SHAPES)
TWELVE_CELL_SHAPES: Tuple[Tuple[int, int], ...] = ((3, 4), (4, 3))
NINE_CELL_SHAPES: Tuple[Tuple[int, int], ...] = ((3, 3),)

# These are deliberately mild: outline uncertainty should make the advisor
# more careful near the chase boundary, not veto a clearly positive bid.
OUTLINE_RISK_CHASE_THRESHOLD = 0.95
OUTLINE_RISK_BUFFER_RATE = 0.07
OUTLINE_RISK_MIN_SCORE = 0.45

THREAT_RANK: Dict[str, int] = {
    "low": 0,
    "medium": 1,
    "high": 2,
    "very_high": 3,
}
THREAT_PROBABILITIES: Dict[str, float] = {
    "very_high": 0.72,
    "high": 0.52,
    "medium": 0.32,
    "low": 0.16,
}
THREAT_AGGRESSION: Dict[str, float] = {
    "very_high": 1.35,
    "high": 1.18,
    "medium": 1.0,
    "low": 0.82,
}


@dataclass(frozen=True)
class VenueEconomics:
    venue: str
    entry_fee: int
    recommended_capital: int
    clue_buy_cost: int
    final_min_bid: int
    bid_steps: Tuple[int, ...]
    early_bid_costs: Dict[int, int]

    @property
    def positive_steps(self) -> Tuple[int, ...]:
        return tuple(s for s in self.bid_steps if s > 0)


def load_venue_economics(
    venue: str = "fuhao",
    roi_config: Optional[Path] = None,
) -> VenueEconomics:
    path = Path(roi_config) if roi_config is not None else DEFAULT_ROI_CONFIG
    raw = json.loads(path.read_text(encoding="utf-8"))
    venues = raw.get("venues", {})
    if venue not in venues:
        raise KeyError(f"unknown venue: {venue}")
    row = venues[venue]
    early = {int(k): int(v) for k, v in (row.get("early_bid_costs") or {}).items()}
    return VenueEconomics(
        venue=venue,
        entry_fee=int(row.get("entry_fee", 0)),
        recommended_capital=int(row.get("recommended_capital", 0)),
        clue_buy_cost=int(row.get("clue_buy_cost", 0)),
        final_min_bid=int(row.get("final_min_bid", 0)),
        bid_steps=tuple(int(x) for x in row.get("bid_steps", [])),
        early_bid_costs=early,
    )


def winner_total_cost(
    entry_fee: int, winner_clue_cost: int, winner_snipe_cost: int, final_bid: int
) -> int:
    """All-in cost of the player who actually wins the box (铁律①)."""
    return (
        int(entry_fee) + int(winner_clue_cost) + int(winner_snipe_cost) + int(final_bid)
    )


def dividend(winner_total_cost_value: int, true_value: float) -> int:
    """25% of the winner's profit, floored; never negative."""
    return int(
        math.floor(0.25 * max(0.0, float(winner_total_cost_value) - float(true_value)))
    )


def _quantile_grid(prediction: PredictionResult) -> List[Tuple[float, float]]:
    """Return ascending (value, probability mass) points from the prediction."""
    points = [
        (max(0.0, prediction.p10), 0.10),
        (max(0.0, prediction.p25), 0.15),
        (max(0.0, prediction.p50), 0.25),
        (max(0.0, prediction.p75), 0.25),
        (max(0.0, prediction.p90), 0.15),
    ]
    points.append((max(0.0, prediction.expected_total * 1.45), 0.10))
    points.sort(key=lambda item: item[0])
    return points


def expected_dividend(prediction: PredictionResult, winner_all_in_cost: int) -> float:
    """E[0.25 * max(0, cost - V)] approximated from the predictive quantiles.

    The density is represented by the quantile grid; below p10 and above the
    final tail we use the same boundary profit, which is conservative and
    keeps the calculation deterministic for tests and offline use.
    """
    cost = float(winner_all_in_cost)
    points = _quantile_grid(prediction)
    total = 0.0
    for value, mass in points:
        total += mass * max(0.0, cost - value)
    return 0.25 * total


def abandon_value(prediction: PredictionResult, winner_all_in_cost: int) -> float:
    """EV of giving up the bid and collecting the 25% dividend."""
    return expected_dividend(prediction, winner_all_in_cost)


def incremental_win_value(values: Sequence[float], target_bid: float) -> float:
    """E[V - target_bid] for the marginal decision to keep bidding.

    Sunk entry/clue/snipe cost is identical in both branches, so it is
    deliberately excluded here.  Iron law ① still uses the full all-in cost
    when computing the dividend paid by the eventual winner.
    """
    if not values:
        return -float(target_bid)
    return float(sum(float(v) for v in values) / len(values)) - float(target_bid)


def expected_net_if_win(
    prediction: PredictionResult,
    target_bid: float,
    sunk_cost: float = 0.0,
    entry_fee: int = 0,
) -> float:
    """Full-cost net return of winning, kept for reporting.

    Never use this value to decide whether to add one more bid: sunk_cost is
    shared by both branches.  Use incremental_win_value() for that decision.
    """
    return float(prediction.expected_total) - (
        float(entry_fee) + float(sunk_cost) + float(target_bid)
    )


def compare_continue_vs_abandon(
    values: Sequence[float],
    target_bid: float,
    expected_dividend_value: float,
    sunk_cost: float = 0.0,
) -> Tuple[bool, Dict[str, float]]:
    """Compare one more bid against taking the dividend.

    Returns (should_continue, detail).  sunk_cost is recorded for reporting
    only; it is identical in both branches and therefore not subtracted.
    """
    continue_ev = incremental_win_value(values, target_bid)
    abandon_ev = float(expected_dividend_value)
    detail = {
        "continue_ev": continue_ev,
        "abandon_ev": abandon_ev,
        "marginal_edge": continue_ev - abandon_ev,
        "target_bid": float(target_bid),
        "sunk_cost_already_sunk": float(sunk_cost),
    }
    return continue_ev > abandon_ev, detail


def clue_pool_information_factor(round_num: int) -> float:
    """Value multiplier for buying a personal clue early.

    The four rounds share one mutually exclusive clue pool (铁律②).  A clue
    bought in R1 still has R2~R4 in which to guide bidding, while an R4 clue
    has no downstream round.  This is deliberately a small multiplier: it
    breaks near-ties toward early information without overpowering price.
    """
    remaining_rounds = max(0, 4 - max(1, int(round_num)))
    return 1.0 + 0.08 * remaining_rounds


def clue_lock_opportunity_cost(
    current_bid: int,
    expected_uplift: float,
    rounds_left: int,
    aggression: float = 1.0,
) -> float:
    """Opportunity cost of locking a leading clue bid that cannot be moved.

    A locked lead cannot chase another card in the same auction window and is
    exposed to a last-second snipe.  The cost grows with the bid size, the
    remaining rounds, and opponent aggression.
    """
    horizon = max(1, int(rounds_left))
    return (
        max(0.0, float(current_bid)) * 0.12 * horizon * max(0.5, float(aggression))
        + expected_uplift * 0.04
    )


def clue_max_wtp(
    prediction: PredictionResult,
    current_bid: int,
    expected_uplift: float,
    rounds_left: int = 1,
    aggression: float = 1.0,
    character_bonus: float = 0.0,
) -> float:
    """Maximum willingness-to-pay for one auction clue (铁律③)."""
    opportunity = clue_lock_opportunity_cost(
        current_bid, expected_uplift, rounds_left, aggression
    )
    liquidity_buffer = prediction.recommended_bid_fair * 0.08
    return max(
        0.0,
        float(current_bid)
        + float(expected_uplift)
        + character_bonus
        - opportunity
        - liquidity_buffer,
    )


@dataclass(frozen=True)
class OutlineRiskSummary:
    """Read-only view of the board's remaining outline uncertainty.

    This is intentionally derived only from the current board snapshot and the
    predictor's item estimates.  It never mutates state, performs I/O, or calls
    the network, so it is safe in the final-auction polling loop.
    """

    dashed_count: int
    dashed_size_variance: float
    dashed_high_star_ambiguous: int
    grey_big_count: int
    grey_big_value_spread: float
    unknown_cells: float
    big12_potential: bool
    big9_potential: bool
    risk_score: float
    notes: List[str]


def _estimate_lookup(
    prediction: PredictionResult,
) -> Dict[Tuple[int, int, int, int, bool], ItemEstimate]:
    lookup: Dict[Tuple[int, int, int, int, bool], ItemEstimate] = {}
    for est in prediction.item_estimates or []:
        key = (
            int(est.r0),
            int(est.c0),
            int(est.r1),
            int(est.c1),
            bool(est.has_outline),
        )
        lookup[key] = est
    return lookup


def _outline_size_variance(shapes: Sequence[Tuple[int, int]]) -> float:
    sizes: List[int] = []
    for shape in shapes:
        try:
            height, width = int(shape[0]), int(shape[1])
        except (TypeError, ValueError, IndexError):
            continue
        if height > 0 and width > 0:
            sizes.append(height * width)
    if len(sizes) < 2:
        return 0.0
    mean = sum(sizes) / len(sizes)
    return sum((size - mean) ** 2 for size in sizes) / len(sizes)


def _has_large_outline_shape(shapes: Sequence[Tuple[int, int]]) -> bool:
    for shape in shapes:
        try:
            if (int(shape[0]), int(shape[1])) in LARGE_OUTLINE_SHAPE_SET:
                return True
        except (TypeError, ValueError, IndexError):
            continue
    return False


def _board_occupancy_mask(items: Sequence[BoardItem]) -> List[List[bool]]:
    """Lower-bound occupancy mask used only for free-space potential checks.

    Solid outlines occupy their whole rectangle.  A dashed anchor occupies only
    its top-left cell here, so the hidden extension is never treated as known
    occupied; the resulting free-space check is an optimistic lower bound.
    """
    mask = [[False] * BOARD_COLS for _ in range(BOARD_ROWS)]
    for item in items:
        r0, r1 = sorted((int(item.r0), int(item.r1)))
        c0, c1 = sorted((int(item.c0), int(item.c1)))
        r0 = max(0, min(BOARD_ROWS - 1, r0))
        r1 = max(0, min(BOARD_ROWS - 1, r1))
        c0 = max(0, min(BOARD_COLS - 1, c0))
        c1 = max(0, min(BOARD_COLS - 1, c1))
        if bool(item.has_outline):
            for rr in range(r0, r1 + 1):
                for cc in range(c0, c1 + 1):
                    mask[rr][cc] = True
        else:
            mask[r0][c0] = True
    return mask


def _has_free_rectangle(
    mask: Sequence[Sequence[bool]], height: int, width: int
) -> bool:
    if height <= 0 or width <= 0:
        return False
    if height > BOARD_ROWS or width > BOARD_COLS:
        return False
    for r in range(BOARD_ROWS - height + 1):
        for c in range(BOARD_COLS - width + 1):
            free = True
            for rr in range(r, r + height):
                for cc in range(c, c + width):
                    if mask[rr][cc]:
                        free = False
                        break
                if not free:
                    break
            if free:
                return True
    return False


def summarize_outline_risk(
    state: MatchState, prediction: PredictionResult
) -> OutlineRiskSummary:
    """Summarize dashed anchors, unknown-quality big grey frames and free space.

    The scan touches at most 120 board cells plus a small fixed set of shape
    checks, keeping the final-auction fast path sub-millisecond.
    """
    estimates = _estimate_lookup(prediction)
    dashed_count = 0
    dashed_variances: List[float] = []
    dashed_high_star_ambiguous = 0
    grey_big_count = 0
    grey_big_value_spread = 0.0
    grey_shapes: List[str] = []

    for item in state.board_items or []:
        key = (
            int(item.r0),
            int(item.c0),
            int(item.r1),
            int(item.c1),
            bool(item.has_outline),
        )
        est = estimates.get(key)
        shapes = (
            list(getattr(est, "allowed_shapes", []) or []) if est is not None else []
        )

        if not bool(item.has_outline):
            dashed_count += 1
            dashed_variances.append(_outline_size_variance(shapes))
            quality = int(item.quality or (est.quality if est else 0) or 0)
            if quality in (4, 5) and _has_large_outline_shape(shapes):
                dashed_high_star_ambiguous += 1
        elif item.quality is None and item.cells >= 4:
            grey_big_count += 1
            if est is not None:
                grey_big_value_spread += max(
                    0.0, float(est.max_value) - float(est.min_value)
                )
            grey_shapes.append(f"{item.cols}×{item.rows}")

    dashed_size_variance = (
        sum(dashed_variances) / len(dashed_variances) if dashed_variances else 0.0
    )
    unknown_cells = max(0.0, float(prediction.unknown_cells or 0.0))
    mask = _board_occupancy_mask(state.board_items or [])
    big12_potential = unknown_cells >= 12 and any(
        _has_free_rectangle(mask, height, width) for height, width in TWELVE_CELL_SHAPES
    )
    big9_potential = unknown_cells >= 9 and any(
        _has_free_rectangle(mask, height, width) for height, width in NINE_CELL_SHAPES
    )

    risk_score = 0.0
    risk_score += min(0.40, 0.10 * dashed_high_star_ambiguous)
    risk_score += min(0.25, 0.08 * grey_big_count)
    risk_score += min(0.10, 0.02 * dashed_count)
    risk_score += min(0.10, grey_big_value_spread / 20_000_000.0)
    if big12_potential:
        risk_score += 0.10
    elif big9_potential:
        risk_score += 0.05
    risk_score = round(min(1.0, risk_score), 3)

    notes: List[str] = []
    if grey_big_count:
        shape_text = "、".join(dict.fromkeys(grey_shapes[:3]))
        suffix = "等" if len(set(grey_shapes)) > 3 else ""
        notes.append(
            f"盘面仍有 {grey_big_count} 个未定品质大轮廓灰框"
            f"（{shape_text}{suffix}），价值波动区间较大"
        )
    if dashed_high_star_ambiguous:
        notes.append(
            f"高星虚线多格歧义：{dashed_high_star_ambiguous} 个 S/Z 虚线锚点"
            "仍可匹配 2×3/3×2/3×3/3×4/4×3 大件，波动区间较大"
        )
    elif dashed_count >= 3:
        notes.append(
            f"盘面仍有 {dashed_count} 个未定虚线锚点，轮廓揭示线索可显著降低尺寸歧义"
        )
    if big12_potential:
        notes.append(
            f"盘面剩余未显露约 {unknown_cells:.0f} 格，"
            "仍具备放置 3×4/4×3 大件的空间潜力"
        )
    elif big9_potential:
        notes.append(
            f"盘面剩余未显露约 {unknown_cells:.0f} 格，仍具备放置 3×3 大件的空间潜力"
        )

    return OutlineRiskSummary(
        dashed_count=dashed_count,
        dashed_size_variance=dashed_size_variance,
        dashed_high_star_ambiguous=dashed_high_star_ambiguous,
        grey_big_count=grey_big_count,
        grey_big_value_spread=grey_big_value_spread,
        unknown_cells=unknown_cells,
        big12_potential=big12_potential,
        big9_potential=big9_potential,
        risk_score=risk_score,
        notes=notes,
    )


@dataclass
class SnipeDecision:
    should_snipe: bool
    success_probability: float
    cost: int
    expected_value: float
    reason: str


def should_snipe(
    round_num: int,
    economics: VenueEconomics,
    prize_value: float,
    threat_level: str = "medium",
    already_sniped: bool = False,
    aggression: float = 1.0,
    outline_risk: Optional[OutlineRiskSummary] = None,
    observed_cost: Optional[int] = None,
) -> SnipeDecision:
    """R2~R4 one global early-snipe opportunity (铁律④)."""
    if already_sniped:
        return SnipeDecision(False, 0.0, 0, 0.0, "本局已使用过抢拍，全局仅一次")
    if round_num < 2 or round_num > 4:
        return SnipeDecision(False, 0.0, 0, 0.0, "抢拍仅在 R2~R4 开放")
    base = THREAT_PROBABILITIES.get(threat_level, THREAT_PROBABILITIES["medium"])
    probability = min(0.95, base * max(0.5, aggression))
    risk_score = 0.0
    if outline_risk is not None:
        risk_score = max(0.0, min(1.0, float(outline_risk.risk_score)))
    # A light uncertainty discount: the iron-law EV formula is unchanged, we
    # only avoid treating a high-variance board as a sure thing.
    if risk_score >= OUTLINE_RISK_MIN_SCORE:
        probability *= max(0.65, 1.0 - 0.12 * risk_score)
    if observed_cost is not None and int(observed_cost) >= 0:
        cost = int(observed_cost)
    else:
        cost = int(economics.early_bid_costs.get(round_num, 0))
    expected_value = probability * max(0.0, float(prize_value)) - cost
    risk_buffer = (
        cost * 0.05 * risk_score if risk_score >= OUTLINE_RISK_MIN_SCORE else 0.0
    )
    ok = expected_value > risk_buffer
    reason = (
        f"抢拍成本 {cost:,}，按 {threat_level} 威胁估算成功率 {probability:.0%}，"
        f"期望 {expected_value:+,.0f}"
    )
    if risk_score >= OUTLINE_RISK_MIN_SCORE and outline_risk is not None:
        reason += "；轮廓风险缓冲 " + f"{risk_buffer:,.0f}"
        if outline_risk.notes:
            reason += "：" + "；".join(outline_risk.notes[:2])
    return SnipeDecision(ok, probability, cost, expected_value, reason)


# --- System 1 / System 2 routing -------------------------------------------
# System 1 (the distilled Jev student) is only an *assistant*.  The hard
# boundary rules above and below (25% dividend, min_to_lead, +50万/+200万
# button steps, [ref_min, ref_max] clipping, character constraints) remain
# deterministic in this module and are never delegated to the model.
S1_CONFIDENCE_THRESHOLD = 0.85
S1_AMBIGUOUS_LOW = 0.45
S1_AMBIGUOUS_HIGH = 0.55
S1_AMBIGUOUS_CARD_MARGIN = 0.08

# Hard guard against a severe S2 overestimate: when the known lower bound is
# below 5% of E[V] while E[V] towers more than 3x over the live leader/minimum,
# chasing the bid is blind.  Mirrors the PPG low-floor guard.
LOW_FLOOR_GUARD_RATIO = 0.05
LOW_FLOOR_OVERESTIMATE_MULT = 3.0


@dataclass(frozen=True)
class SystemRoute:
    """Observable decision about which engine should drive this frame."""

    route: str  # "S1" or "S2"
    reason: str
    confidence: float = 0.0
    ambiguous: bool = False

    @property
    def uses_system1(self) -> bool:
        return self.route == "S1"

    def as_dict(self) -> Dict[str, object]:
        return {
            "decision_route": self.route,
            "route_reason": self.reason,
            "s1_confidence": round(float(self.confidence), 4),
            "s1_ambiguous": bool(self.ambiguous),
        }


def _packet_field(packet: object, key: str, default: object = None) -> object:
    if isinstance(packet, Mapping):
        return packet.get(key, default)
    return getattr(packet, key, default)


def resolve_system_route(
    packet: object,
    jev_result: object,
    parse_confidence: Optional[str] = None,
) -> SystemRoute:
    """Decide whether System 1 is trustworthy for this packet.

    Conditions mirror the product boundary: OCR must not be low confidence,
    the clue table must expose a legal ``[ref_min, ref_max]`` interval, the
    Jev result must exist with confidence >= 0.85, and no per-card / score
    probability may sit in the 0.45~0.55 coin-flip band.
    """
    confidence_label = parse_confidence
    if confidence_label is None:
        confidence_label = _packet_field(packet, "parse_confidence", "high")
    confidence_label = str(confidence_label or "high").strip().lower()

    if confidence_label == "low":
        return SystemRoute("S2", "OCR 置信度低，回退 System 2 蒙特卡洛/约束求解")

    try:
        ref_min = float(_packet_field(packet, "ref_min", 0.0) or 0.0)
        ref_max = float(_packet_field(packet, "ref_max", 0.0) or 0.0)
    except (TypeError, ValueError):
        ref_min = ref_max = 0.0
    if not (ref_max > ref_min and ref_max > 0.0):
        return SystemRoute("S2", "缺少合法 [ref_min, ref_max] 区间，回退 System 2")

    if jev_result is None:
        return SystemRoute("S2", "Jev 推理不可用，回退 System 2 蒙特卡洛/约束求解")

    try:
        confidence = float(getattr(jev_result, "confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence < S1_CONFIDENCE_THRESHOLD:
        return SystemRoute(
            "S2",
            f"Jev 置信度 {confidence:.0%} < {S1_CONFIDENCE_THRESHOLD:.0%}，回退 System 2",
            confidence=confidence,
        )

    card_probs = tuple(
        float(p) for p in (getattr(jev_result, "card_positive_prob", ()) or ())
    )
    ambiguous = bool(getattr(jev_result, "is_ambiguous", False))
    if card_probs:
        ordered_cards = sorted(card_probs, reverse=True)
        top_card = ordered_cards[0]
        card_margin = (
            ordered_cards[0] - ordered_cards[1] if len(ordered_cards) > 1 else 0.0
        )
        if (
            S1_AMBIGUOUS_LOW <= top_card <= S1_AMBIGUOUS_HIGH
            and card_margin < S1_AMBIGUOUS_CARD_MARGIN
        ):
            ambiguous = True
    if ambiguous:
        return SystemRoute(
            "S2",
            "S1 概率落在 0.45~0.55 五五开模糊区，唤醒 System 2 兜底",
            confidence=confidence,
            ambiguous=True,
        )

    return SystemRoute(
        "S1",
        f"Jev 快判置信度 {confidence:.0%}，采纳 System 1 辅助估值/线索/终拍",
        confidence=confidence,
    )


def system1_card_signal(
    jev_result: object,
    card_index: Optional[int],
) -> Optional[Dict[str, float]]:
    """Per-card S1 signal for a 1-based clue card index."""
    if jev_result is None or card_index is None:
        return None
    try:
        index = int(card_index) - 1
    except (TypeError, ValueError):
        return None
    probs = tuple(getattr(jev_result, "card_positive_prob", ()) or ())
    snipe = tuple(getattr(jev_result, "card_opponent_snipe_prob", ()) or ())
    net = tuple(getattr(jev_result, "card_expected_positive_net", ()) or ())
    if index < 0 or index >= len(probs):
        return None
    return {
        "positive_prob": float(probs[index]),
        "opponent_snipe_prob": float(snipe[index]) if index < len(snipe) else 0.0,
        "expected_positive_net": float(net[index]) if index < len(net) else 0.0,
    }


def blend_system1_valuation(
    prediction: PredictionResult,
    jev_result: object,
    weight: float = 0.25,
) -> PredictionResult:
    """Blend the model's score expectation into the Monte-Carlo valuation.

    Only the monetary estimates are nudged; ``known_min``/``known_max`` and
    all downstream button arithmetic stay anchored to the existing prediction.
    """
    if jev_result is None:
        return prediction
    try:
        target = float(getattr(jev_result, "score_expected", 0.0) or 0.0)
    except (TypeError, ValueError):
        return prediction
    if target <= 0.0:
        return prediction
    base = float(prediction.expected_total or 0.0)
    if base <= 0.0:
        return prediction
    w = max(0.0, min(1.0, float(weight)))
    blended = (1.0 - w) * base + w * target
    ratio = blended / base
    updates = {"expected_total": blended}
    for field_name in ("median_total", "p10", "p25", "p75", "p90"):
        value = getattr(prediction, field_name, None)
        if value is not None:
            updates[field_name] = float(value) * ratio
    return prediction.model_copy(update=updates)


@dataclass
class FinalBidPlan:
    action: str  # raise, hold, abandon
    target_bid: int
    increment: int
    remaining_bids: int
    max_bids: int
    expected_value: float
    expected_dividend: float
    incremental_value: float
    all_in_cost: int
    reason: str
    instruction: str
    press_path: Tuple[int, ...] = ()


def _clamp_remaining(raw: Optional[int], maximum: int = 5) -> int:
    if raw is None:
        return maximum
    return max(0, min(maximum, int(raw)))


# Upper bound on button presses used to reach a target.  The +/- buttons only
# edit the pending bid (they do not spend one of the 5 bids), so a handful of
# presses is realistic; anything needing more is treated as unreachable.
MAX_STEP_PRESSES = 6


def _button_search(
    current: int,
    steps: Sequence[int],
    max_presses: int = MAX_STEP_PRESSES,
) -> Tuple[set, Dict[int, Tuple[int, int]]]:
    """Breadth-first walk over the prices reachable from ``current``.

    ``steps`` are the signed button values exactly as the venue offers them
    (e.g. -500,000 / +500,000 / +2,000,000), so only genuine single presses are
    traversed.  Returns the reachable price set plus a parent map
    ``price -> (previous_price, step)`` for path reconstruction.
    """
    deltas = sorted({int(s) for s in steps if int(s)})
    start = int(current)
    parents: Dict[int, Tuple[int, int]] = {}
    seen = {start}
    frontier = [start]
    for _ in range(max(0, int(max_presses))):
        nxt: List[int] = []
        for price in frontier:
            for delta in deltas:
                cand = price + delta
                if cand <= 0 or cand in seen:
                    continue
                seen.add(cand)
                parents[cand] = (price, delta)
                nxt.append(cand)
        frontier = nxt
        if not frontier:
            break
    return seen, parents


def _press_path(
    current: int,
    target: int,
    steps: Sequence[int],
    max_presses: int = MAX_STEP_PRESSES,
) -> Optional[List[int]]:
    """Shortest button sequence from ``current`` to ``target``.

    Returns ``None`` when the target cannot be reached with the venue buttons
    within ``max_presses`` presses, ``[]`` when no press is needed.
    """
    seen, parents = _button_search(current, steps, max_presses)
    goal = int(target)
    if goal not in seen:
        return None
    path: List[int] = []
    node = goal
    while node != int(current):
        prev, delta = parents[node]
        path.append(delta)
        node = prev
    return list(reversed(path))


def _min_reachable_at_least(
    current: int,
    steps: Sequence[int],
    floor: int,
    max_presses: int = MAX_STEP_PRESSES,
) -> Optional[int]:
    """Cheapest price the buttons can dial that is >= ``floor`` (None if none)."""
    reachable, _ = _button_search(current, steps, max_presses)
    legal = sorted(price for price in reachable if price >= int(floor))
    return legal[0] if legal else None


def _align_target(
    current: int,
    minimum: int,
    steps: Sequence[int],
    predicted: float,
    ceiling_rate: float = 1.25,
) -> int:
    """Snap the desired raise to a price the venue buttons can actually reach.

    The buttons are relative to the current bid, so a price that is a multiple
    of the smallest step is not necessarily reachable.  In 富豪场 the buttons
    are -500k / +500k / +2M: from 600,000 the grid is 1,100,000 / 1,600,000 /
    2,600,000, and 1,000,000 (what rounding from zero used to produce) can
    never be entered.  A target the player cannot dial in is worse than no
    target at all, so the snapped price is chosen from the reachable set.
    """
    current = int(current)
    base = max(1, min((abs(int(s)) for s in steps if s), default=250_000))
    desired = max(current + base, int(minimum), current)
    rounded = int(math.ceil(desired / base) * base)
    # Do not chase a bid far above the predictive distribution.  The ceiling
    # must still admit the table minimum, otherwise a low prediction would
    # produce a target below the legal minimum raise.
    ceiling = max(int(minimum), int(predicted * max(1.0, ceiling_rate)))
    want = max(current, min(rounded, ceiling))

    reachable, _ = _button_search(current, steps)
    legal = sorted(price for price in reachable if price >= desired)
    if not legal:
        # No button path exists (unknown/empty steps): keep the old behaviour.
        return want
    under = [price for price in legal if price <= ceiling]
    pool = under or legal
    return min(pool, key=lambda price: (abs(price - want), price))


def _leader_bid(final: FinalBidState) -> int:
    """Highest bid currently on the table (0 when the panel was unreadable)."""
    values = [int(v or 0) for v in (final.rank_bid_values or [])]
    values.extend(int(row.bid or 0) for row in (final.rankings or []))
    return max(values, default=0)


def _my_rank(final: FinalBidState) -> Optional[int]:
    for row in final.rankings or []:
        if row.is_self and int(row.rank or 0) > 0:
            return int(row.rank)
    return None


def _min_positive_step(steps: Sequence[int]) -> Optional[int]:
    positives = [int(s) for s in steps if int(s) > 0]
    return min(positives) if positives else None


STYLE_AGGRESSIVE = "aggressive_bidder"
STYLE_DIVIDEND = "dividend_camper"
STYLE_SNIPER = "stealth_sniper"
OPPONENT_STYLES: Tuple[str, ...] = (STYLE_AGGRESSIVE, STYLE_DIVIDEND, STYLE_SNIPER)

_AGGRESSIVE_ARCHETYPES = frozenset({"快攻抢拍", "抢拍掀桌", "以拍养拍"})
_CAMPER_ARCHETYPES = frozenset(
    {
        "高星情报",
        "R4天眼",
        "逐级排空",
        "灰框轮廓",
        "零本控本",
        "品类排空",
        "收藏专精",
        "R4定型",
    }
)
_SNIPER_ARCHETYPES = frozenset({"窃取跟牌", "R4天眼"})


def _normalise_style_weights(weights: Mapping[str, float]) -> Dict[str, float]:
    values = {
        style: max(0.0, float(weights.get(style, 0.0))) for style in OPPONENT_STYLES
    }
    total = sum(values.values())
    if total <= 0:
        return {style: 1.0 / len(OPPONENT_STYLES) for style in OPPONENT_STYLES}
    return {style: values[style] / total for style in OPPONENT_STYLES}


def _style_prior(profile: object, round_num: int) -> Dict[str, float]:
    """Static ``characters.json`` prior for one opponent's behavioral style."""
    archetype = str(getattr(profile, "archetype", "") or "")
    snipe_risk = str(getattr(profile, "snipe_risk", "low") or "low")
    threat = str(getattr(profile, "threat_level", "medium") or "medium")
    threat_by_round = getattr(profile, "threat_by_round", {}) or {}
    round_threat = str(
        threat_by_round.get(str(round_num), threat_by_round.get(round_num, threat))
        or threat
    )

    weights = {STYLE_AGGRESSIVE: 0.30, STYLE_DIVIDEND: 0.44, STYLE_SNIPER: 0.26}
    if archetype in _AGGRESSIVE_ARCHETYPES:
        weights[STYLE_AGGRESSIVE] += 0.42
        weights[STYLE_DIVIDEND] -= 0.14
    if archetype in _CAMPER_ARCHETYPES:
        weights[STYLE_DIVIDEND] += 0.16
    if archetype in _SNIPER_ARCHETYPES:
        weights[STYLE_SNIPER] += 0.18
    if snipe_risk == "very_high":
        weights[STYLE_SNIPER] += 0.30
        weights[STYLE_AGGRESSIVE] += 0.10
    elif snipe_risk == "high":
        weights[STYLE_SNIPER] += 0.20
    elif snipe_risk == "medium":
        weights[STYLE_SNIPER] += 0.10
    threat_bonus = THREAT_AGGRESSION.get(threat, 1.0) - 1.0
    weights[STYLE_AGGRESSIVE] += max(0.0, threat_bonus) * 0.20
    if round_threat in {"high", "very_high"}:
        weights[STYLE_AGGRESSIVE] += 0.10
        weights[STYLE_SNIPER] += 0.04
    return _normalise_style_weights(weights)


def _opponent_evidence(state: MatchState) -> Dict[int, Dict[str, float]]:
    """Per-seat online evidence from ``behavior`` + ``events``."""
    evidence: Dict[int, Dict[str, float]] = {}

    def bucket(seat: int) -> Dict[str, float]:
        return evidence.setdefault(
            seat,
            {
                "bid_clue": 0.0,
                "lock_clue": 0.0,
                "snipe_rush": 0.0,
                "final_bid": 0.0,
                "pass": 0.0,
                "buy_clue": 0.0,
                "total": 0.0,
                "spent_est": 0.0,
                "clues_won": 0.0,
                "sniped_rounds": 0.0,
                "skill_signal": 0.0,
            },
        )

    for behavior in state.behavior or []:
        seat = int(behavior.seat or 0)
        if seat <= 1:
            continue
        row = bucket(seat)
        row["spent_est"] = max(row["spent_est"], float(behavior.spent_est or 0.0))
        row["clues_won"] = max(row["clues_won"], float(behavior.clues_won or 0.0))
        row["sniped_rounds"] = max(
            row["sniped_rounds"], float(len(behavior.sniped_rounds or []))
        )
        skills = behavior.skill_counter or {}
        if int(skills.get("snipe_bonus_clues", 0) or 0) > 0:
            row["skill_signal"] += 0.4
        if int(skills.get("auction_win_bonus_full_items", 0) or 0) > 0:
            row["skill_signal"] += 0.25
        if int(skills.get("clues_stolen", 0) or 0) > 0:
            row["skill_signal"] += 0.2
        if int(skills.get("free_clues_used", 0) or 0) > 0:
            row["skill_signal"] -= 0.1

    for event in state.events or []:
        if bool(getattr(event, "is_self", False)):
            continue
        seat = int(getattr(event, "seat", 0) or 0)
        if seat <= 1:
            continue
        row = bucket(seat)
        key = str(getattr(event, "event_type", "pass") or "pass")
        if key not in row:
            key = "pass"
        row[key] += 1.0
        row["total"] += 1.0
    return evidence


def infer_dynamic_opponent_posteriors(
    state: MatchState,
) -> Dict[int, Dict[str, float]]:
    """P2–P4 online behavioral-style posterior for every opponent seat.

    Starts from each character's static ``opponent_modeling`` prior and applies
    deterministic, normalized evidence from ``state.behavior`` (spent / clues /
    sniped rounds / skill counters) and ``state.events`` (bid_clue, lock_clue,
    snipe_rush, final_bid, pass).  Style keys are ``aggressive_bidder``,
    ``dividend_camper`` and ``stealth_sniper`` and always sum to 1.
    """
    evidence = _opponent_evidence(state)
    round_num = max(1, int(state.round_num or 1))
    # P1 is mostly prior; P2/P3/P4 progressively trust the online evidence.
    online_weight = min(1.0, max(0.0, (round_num - 1) / 3.0))
    if round_num == 1:
        # R1 auction bidding is already informative: a 10k~20k clue fight is
        # not "no data".  Let the observed peak lift the online weight early
        # instead of discarding a strong signal until R2.
        auction_prices = [
            int(offer.current_bid or offer.next_bid or offer.price or 0)
            for offer in state.round_offers or []
            if str(getattr(offer, "offer_type", "")) == "auction"
        ]
        peak = max(auction_prices, default=0)
        if peak >= 8_000:
            online_weight = max(online_weight, min(0.35, peak / 40_000.0))
    posteriors: Dict[int, Dict[str, float]] = {}
    # Prefer seated players, but keep tracking an opponent that only appears in
    # behavior / event telemetry (e.g. OCR missed the seat row).
    seat_slugs: Dict[int, Optional[str]] = {}
    for player in state.players or []:
        seat = int(player.seat or 0)
        if seat > 1:
            seat_slugs.setdefault(seat, player.character_slug)
    for behavior in state.behavior or []:
        seat = int(behavior.seat or 0)
        if seat > 1 and not seat_slugs.get(seat):
            seat_slugs[seat] = behavior.character_slug
    for event in state.events or []:
        if event.is_self:
            continue
        seat = int(event.seat or 0)
        if seat > 1 and not seat_slugs.get(seat):
            seat_slugs[seat] = event.character_slug
    for seat, slug in seat_slugs.items():
        profile = None
        if slug:
            try:
                profile = get_character(slug)
            except Exception:
                profile = None
        weights = (
            _style_prior(profile, round_num)
            if profile is not None
            else {
                STYLE_AGGRESSIVE: 0.33,
                STYLE_DIVIDEND: 0.34,
                STYLE_SNIPER: 0.33,
            }
        )
        row = evidence.get(seat)
        if row and (row["total"] > 0 or row["spent_est"] > 0 or row["clues_won"] > 0):
            total = max(1.0, row["total"])
            bid_rate = (row["bid_clue"] + row["lock_clue"]) / total
            pass_rate = row["pass"] / total
            spend_pressure = min(1.0, row["spent_est"] / 2_000_000.0)
            clue_pressure = min(1.0, row["clues_won"] / 4.0)
            snipe_pressure = min(1.0, row["sniped_rounds"] / 2.0)
            delta = {
                STYLE_AGGRESSIVE: 0.0,
                STYLE_DIVIDEND: 0.0,
                STYLE_SNIPER: 0.0,
            }
            delta[STYLE_AGGRESSIVE] += (
                0.55 * bid_rate
                + 0.30 * spend_pressure
                + 0.18 * clue_pressure
                + 0.22 * min(1.0, row["snipe_rush"])
                + 0.22 * min(1.0, row["final_bid"])
                + 0.20 * max(0.0, row["skill_signal"])
            )
            delta[STYLE_DIVIDEND] += (
                0.55 * pass_rate
                + 0.25 * (1.0 - spend_pressure)
                + 0.15 * (1.0 - clue_pressure)
                + 0.10 * max(0.0, -row["skill_signal"])
            )
            delta[STYLE_SNIPER] += (
                0.60 * snipe_pressure
                + 0.30 * min(1.0, row["snipe_rush"])
                + 0.20 * min(1.0, row["final_bid"])
                + 0.10 * min(1.0, row["skill_signal"])
            )
            for style in OPPONENT_STYLES:
                weights[style] += online_weight * delta[style]
        posteriors[seat] = _normalise_style_weights(weights)
    return posteriors


def _dynamic_opponent_style(
    state: MatchState,
    posteriors: Optional[Mapping[int, Mapping[str, float]]] = None,
) -> Dict[str, object]:
    """Aggregate only opponents with real online evidence into bid pressure."""
    posts = (
        dict(posteriors)
        if posteriors is not None
        else infer_dynamic_opponent_posteriors(state)
    )
    evidence = _opponent_evidence(state)
    active: List[Dict[str, float]] = []
    for seat, post in posts.items():
        row = evidence.get(int(seat))
        if not row:
            continue
        if (
            row["total"] > 0
            or row["spent_est"] > 0
            or row["clues_won"] > 0
            or row["sniped_rounds"] > 0
        ):
            active.append(
                {style: float(post.get(style, 0.0)) for style in OPPONENT_STYLES}
            )
    if not active:
        return {
            "aggressive_pressure": 0.0,
            "camper_pressure": 0.0,
            "sniper_pressure": 0.0,
            "ceiling_rate": 1.25,
            "continue_buffer_rate": 0.0,
            "active_seats": 0,
            "note": "",
        }

    def mean(style: str) -> float:
        return sum(row[style] for row in active) / len(active)

    aggressive = max(0.0, mean(STYLE_AGGRESSIVE) - 0.30)
    camper = max(0.0, mean(STYLE_DIVIDEND) - 0.40)
    sniper = max(0.0, mean(STYLE_SNIPER) - 0.26)
    ceiling_rate = max(1.10, 1.25 - 0.08 * aggressive - 0.03 * camper - 0.05 * sniper)
    buffer_rate = 0.04 * aggressive + 0.02 * sniper + 0.015 * camper
    style_bits = []
    if aggressive > 0.02:
        style_bits.append(f"激进抬价 {aggressive:.2f}")
    if camper > 0.02:
        style_bits.append(f"苟分吃分红 {camper:.2f}")
    if sniper > 0.02:
        style_bits.append(f"隐身狙击 {sniper:.2f}")
    note = ""
    if style_bits:
        note = (
            f"动态对手画像（{len(active)} 席在线）："
            + "、".join(style_bits)
            + f"；追价上限系数调整为 ×{ceiling_rate:.2f}"
        )
    return {
        "aggressive_pressure": aggressive,
        "camper_pressure": camper,
        "sniper_pressure": sniper,
        "ceiling_rate": ceiling_rate,
        "continue_buffer_rate": buffer_rate,
        "active_seats": len(active),
        "note": note,
    }


def plan_final_bid(
    prediction: PredictionResult,
    state: MatchState,
    economics: VenueEconomics,
    outline_risk: Optional[OutlineRiskSummary] = None,
    opponent_posteriors: Optional[Mapping[int, Mapping[str, float]]] = None,
) -> FinalBidPlan:
    """Plan the next final-auction bid using incremental economics (铁律⑤)."""
    final = state.final_bid_state or FinalBidState()
    max_bids = int(final.max_bids or 5)
    remaining = _clamp_remaining(final.remaining_bids, max_bids)
    current = int(final.my_bid or 0)
    minimum = int(final.min_bid or economics.final_min_bid or 0)
    steps = list(economics.bid_steps or final.step_options)
    predicted = float(prediction.expected_total)
    ev = predicted

    leader_bid = _leader_bid(final)
    my_rank = _my_rank(final)
    min_step = _min_positive_step(steps)
    notes: List[str] = []
    if not final.rankings and not final.rank_bid_values:
        notes.append("未能读取排行榜，仅按场馆最低加价估算")
    if final.must_raise:
        notes.append("确认键提示「请提高出价」")
    rank_note = f"（当前第 {my_rank} 名）" if my_rank else ""
    # Our own bid being the highest on the table means we are leading even when
    # the seat badge was unreadable and ``is_leading`` came back False.
    # A "请提高出价" confirm button is the game's own statement that the pending
    # bid is not enough, so it overrides both the badge and the bid comparison.
    leading = not final.must_raise and (
        bool(final.is_leading) or (leader_bid > 0 and current >= leader_bid)
    )
    # 铁律：领先者绝不能再对自己加价；只有落后时才把"追到领先"作为目标下限。
    min_to_lead = 0
    if not leading and leader_bid > 0:
        if min_step is not None:
            min_to_lead = leader_bid + min_step
        else:
            min_to_lead = int(math.ceil(leader_bid * 1.05))
            notes.append("场馆步长未知，按领先价 +5% 估算追平所需出价")

    if remaining <= 0:
        all_in = int(state.sunk_cost) + int(economics.entry_fee) + current
        div = expected_dividend(prediction, all_in)
        reason = "本局 5 次有效出价已用尽，无法继续加价，只能接受当前排名"
        return FinalBidPlan(
            "abandon",
            current,
            0,
            0,
            max_bids,
            ev,
            div,
            incremental_win_value([predicted], current),
            all_in,
            reason,
            "停止出价，等待结算并核对分红",
        )

    risk = (
        outline_risk
        if outline_risk is not None
        else summarize_outline_risk(state, prediction)
    )
    risk_score = max(0.0, min(1.0, float(risk.risk_score)))
    risk_note = ""
    if risk_score >= OUTLINE_RISK_MIN_SCORE and risk.notes:
        risk_note = "；轮廓不确定性：" + "；".join(risk.notes[:2])

    opponent_style = _dynamic_opponent_style(state, opponent_posteriors)
    dynamic_note = str(opponent_style.get("note", "") or "")
    if dynamic_note and dynamic_note not in notes:
        notes.append(dynamic_note)

    note_text = ("；" + "；".join(notes)) if notes else ""

    if leading:
        all_in = int(state.sunk_cost) + int(economics.entry_fee) + current
        win_value = incremental_win_value([predicted], current)
        reason = (
            f"当前出价 {current:,} 已领先{rank_note}；E[V]={ev:,.0f}，"
            f"赢下净收益约 {ev - all_in:,.0f}。"
            f"加价只会抬高自身成本，保留 {remaining} 次出价等待对手超价"
            f"{risk_note}{note_text}"
        )
        return FinalBidPlan(
            "hold",
            current,
            0,
            remaining,
            max_bids,
            ev,
            0.0,
            win_value,
            all_in,
            reason,
            f"保持领先，暂不加价（还剩 {remaining} 次）",
            (),
        )

    has_placed_final_bid = current > 0

    # Hard S2 overestimate guard: a <5% known-floor ratio combined with an E[V]
    # more than 3x the live leader/minimum must never drive blind chasing.
    known_min = float(prediction.known_min or 0.0)
    low_floor_ratio = known_min / predicted if predicted > 0 else 1.0
    low_floor_anchor = max(leader_bid, minimum)
    if (
        predicted > 0
        and known_min > 0
        and low_floor_anchor > 0
        and low_floor_ratio < LOW_FLOOR_GUARD_RATIO
        and predicted > LOW_FLOOR_OVERESTIMATE_MULT * low_floor_anchor
    ):
        leader_all_in = int(state.sunk_cost) + int(economics.entry_fee) + leader_bid
        div = (
            expected_dividend(prediction, leader_all_in)
            if has_placed_final_bid
            else 0.0
        )
        reason = (
            f"风控硬护栏触发：已知保底 {known_min:,.0f} 仅占 E[V] {predicted:,.0f} 的 "
            f"{low_floor_ratio * 100:.1f}%（< {LOW_FLOOR_GUARD_RATIO * 100:.0f}%），"
            f"且 E[V] 超过当前门槛 {low_floor_anchor:,} 的 "
            f"{LOW_FLOOR_OVERESTIMATE_MULT:.1f} 倍，疑似 S2 严重高估；"
            f"禁止盲目跟拍/加价，转为放弃"
            f"{'（可吃 25% 分红 ' + format(div, ',.0f') + '）' if has_placed_final_bid else '（未出价分红为 0）'}"
            f"{risk_note}{note_text}"
        )
        return FinalBidPlan(
            "abandon",
            current,
            0,
            remaining,
            max_bids,
            ev,
            div,
            incremental_win_value([predicted], current),
            leader_all_in,
            reason,
            "风控警示：保底比 <5% 且 E[V] 疑似严重高估，放弃加价避免高位接盘",
            (),
        )

    # Chasing the lead above the predictive distribution destroys the 25%
    # dividend for nothing; use the wider of E[V]×1.25 and P90 so a high-variance
    # box is not abandoned just because its mean is low.
    ceiling_rate = float(opponent_style.get("ceiling_rate", 1.25) or 1.25)
    chase_ceiling = max(predicted * ceiling_rate, float(prediction.p90 or 0.0))
    if min_to_lead > 0 and min_to_lead > chase_ceiling:
        leader_all_in = int(state.sunk_cost) + int(economics.entry_fee) + leader_bid
        div = (
            expected_dividend(prediction, leader_all_in)
            if has_placed_final_bid
            else 0.0
        )
        step_text = f"{min_step:,}" if min_step is not None else "未知"
        div_note = (
            f"放弃加价可吃 25% 分红约 {div:,.0f}"
            if has_placed_final_bid
            else "本局未出价，放弃分红为 0"
        )
        reason = (
            f"追到领先需 {min_to_lead:,}（领先价 {leader_bid:,} + 最小步长 {step_text}）"
            f"{rank_note}，已超过估值上限 {chase_ceiling:,.0f}"
            f"（E[V]×{ceiling_rate:.2f} 与 P90 取大）；{div_note}"
            f"{risk_note}{note_text}"
        )
        return FinalBidPlan(
            "abandon",
            current,
            0,
            remaining,
            max_bids,
            ev,
            div,
            incremental_win_value([predicted], current),
            leader_all_in,
            reason,
            (
                f"放弃加价，接受 25% 分红（约 {div:,.0f}）"
                if has_placed_final_bid
                else "放弃加价，避免高位接盘（未出价分红为 0）"
            ),
            (),
        )

    if min_to_lead > 0:
        # Take the cheapest dialable price that actually wins the lead; never
        # round it past what the table already asks for.
        target = _min_reachable_at_least(current, steps, min_to_lead)
        if target is None:
            leader_all_in = int(state.sunk_cost) + int(economics.entry_fee) + leader_bid
            div = (
                expected_dividend(prediction, leader_all_in)
                if has_placed_final_bid
                else 0.0
            )
            div_note = (
                f"放弃加价可吃 25% 分红约 {div:,.0f}"
                if has_placed_final_bid
                else "本局未出价，放弃分红为 0"
            )
            reason = (
                f"追到领先需 {min_to_lead:,}（领先价 {leader_bid:,}）{rank_note}，"
                f"但 {MAX_STEP_PRESSES} 次按钮内拨不到该价格；"
                f"{div_note}{risk_note}{note_text}"
            )
            return FinalBidPlan(
                "abandon",
                current,
                0,
                remaining,
                max_bids,
                ev,
                div,
                incremental_win_value([predicted], current),
                leader_all_in,
                reason,
                (
                    f"放弃加价，接受 25% 分红（约 {div:,.0f}）"
                    if has_placed_final_bid
                    else "放弃加价（未出价分红为 0）"
                ),
                (),
            )
    else:
        target = _align_target(
            current, int(minimum), steps, predicted, ceiling_rate=ceiling_rate
        )
    increment = max(0, target - current)
    all_in_cost = int(state.sunk_cost) + int(economics.entry_fee) + target
    if not has_placed_final_bid:
        div = 0.0
    elif leader_bid > 0:
        leader_all_in = int(state.sunk_cost) + int(economics.entry_fee) + leader_bid
        div = expected_dividend(prediction, leader_all_in)
    else:
        div = expected_dividend(prediction, all_in_cost)
    values = [
        prediction.p10,
        prediction.p25,
        prediction.p50,
        prediction.p75,
        prediction.p90,
    ]
    should_continue, detail = compare_continue_vs_abandon(
        values, target, div, state.sunk_cost
    )
    edge = detail["marginal_edge"]

    # The 25% dividend and E[V-target] formulas above are untouched.  Near the
    # chase boundary only, require the incremental edge to also clear a small
    # uncertainty buffer; this is a conservative gate, not a new EV formula.
    risk_buffer = 0.0
    detail["outline_risk_buffer"] = 0.0
    if (
        risk_score >= OUTLINE_RISK_MIN_SCORE
        and predicted > 0
        and target >= predicted * OUTLINE_RISK_CHASE_THRESHOLD
    ):
        risk_buffer = predicted * OUTLINE_RISK_BUFFER_RATE * risk_score
        detail["outline_risk_buffer"] = risk_buffer

    # Dynamic opponent style only tightens the boundary near the chase edge:
    # aggressive bidders make the same raise less likely to survive, while
    # passive dividend campers should not be over-bid.
    dynamic_buffer = 0.0
    detail["dynamic_opponent_buffer"] = 0.0
    if (
        predicted > 0
        and target >= predicted * OUTLINE_RISK_CHASE_THRESHOLD
        and float(opponent_style.get("continue_buffer_rate", 0.0) or 0.0) > 0
    ):
        dynamic_buffer = predicted * float(opponent_style["continue_buffer_rate"])
        detail["dynamic_opponent_buffer"] = dynamic_buffer

    total_buffer = risk_buffer + dynamic_buffer
    if total_buffer > 0:
        should_continue = detail["continue_ev"] > detail["abandon_ev"] + total_buffer
    risk_buffer_note = (
        f"；轮廓风险缓冲 {risk_buffer:,.0f}（风险分 {risk_score:.2f}）"
        if risk_buffer > 0
        else ""
    )
    dynamic_buffer_note = (
        f"；动态对手缓冲 {dynamic_buffer:,.0f}" if dynamic_buffer > 0 else ""
    )

    if not should_continue:
        if total_buffer > 0:
            buffer_bits = []
            if risk_buffer > 0:
                buffer_bits.append(
                    f"轮廓风险缓冲 {risk_buffer:,.0f}（风险分 {risk_score:.2f}）"
                )
            if dynamic_buffer > 0:
                buffer_bits.append(f"动态对手缓冲 {dynamic_buffer:,.0f}")
            reason = (
                f"增量 E[V-出价]={detail['continue_ev']:,.0f} 低于放弃分红 "
                f"E[dividend]={div:,.0f} 加"
                + " + ".join(buffer_bits)
                + "，继续加价会侵蚀净收益"
            )
        else:
            reason = (
                f"增量 E[V-出价]={detail['continue_ev']:,.0f} 低于放弃分红 "
                f"E[dividend]={div:,.0f}，继续加价会侵蚀净收益"
            )
        reason += risk_note + note_text
        return FinalBidPlan(
            "abandon",
            current,
            0,
            remaining,
            max_bids,
            ev,
            div,
            detail["continue_ev"],
            all_in_cost,
            reason,
            f"放弃加价，接受 25% 分红（约 {div:,.0f}）",
        )

    path = _press_path(current, target, steps) or []
    press_note = ""
    if path:
        presses = "、".join(
            f"{'+' if delta > 0 else '-'}{abs(delta):,}" for delta in path
        )
        press_note = f"，按 {presses}"
    lead_note = ""
    if leader_bid > 0:
        lead_note = f"，可超过领先价 {leader_bid:,}"
    reason = (
        f"增量 E[V-出价]={detail['continue_ev']:,.0f} 高于放弃分红 {div:,.0f}，"
        f"边际优势 {edge:+,.0f}；目标出价 {target:,}，剩余 {remaining} 次"
        f"{risk_buffer_note}{dynamic_buffer_note}{risk_note}{note_text}"
    )
    return FinalBidPlan(
        "raise",
        target,
        target - current,
        remaining,
        max_bids,
        ev,
        div,
        detail["continue_ev"],
        all_in_cost,
        reason,
        f"加价至 {target:,}（+{target - current:,}{press_note}）{lead_note}，"
        f"还剩 {remaining} 次",
        tuple(path),
    )


@dataclass
class PlayerIntel:
    seat: int
    character_slug: Optional[str]
    character_name: Optional[str]
    threat_level: str
    warnings: List[str]
    archetype: str = ""
    snipe_risk: str = "low"


def infer_opponent_info(
    players: Sequence[PlayerSlot], round_num: int
) -> List[PlayerIntel]:
    r = max(1, int(round_num or 1))
    result: List[PlayerIntel] = []
    for player in players:
        profile = None
        if player.character_slug:
            try:
                profile = get_character(player.character_slug)
            except KeyError:
                profile = None

        if profile is not None:
            threat = profile.effective_threat(r)
            archetype = profile.archetype
            snipe_risk = profile.snipe_risk
        else:
            threat = player.threat_level or "medium"
            archetype = getattr(player, "archetype", "") or ""
            snipe_risk = "low"

        warnings: List[str] = list(player.warnings or [])
        if not player.is_self:
            if threat in {"high", "very_high"}:
                prefix = (
                    f"{player.seat}P {archetype}" if archetype else f"{player.seat}P"
                )
                warnings.append(f"{prefix} · 威胁 {threat}")
            if player.character_slug == "fioni" and r >= 2:
                warnings.append("菲欧妮 R2~R4 抢拍白送 2 线索，极高截断风险")
            if player.character_slug == "kafka" and 2 <= r <= 4:
                warnings.append(
                    "卡芙卡 R1 已锁 Z 级件数，警惕 R2~R4 快攻抢拍或抬价做局"
                )
            if player.character_slug == "severian" and r <= 4:
                warnings.append("赛维里安拍得线索额外 2 件完整物品，线索拍卖高进攻")
            if player.character_slug == "lemier" and r == 3:
                warnings.append(
                    "蕾米埃尔下轮(R4)全显品质，我方若优势明确可评估 R3 抢拍卡死她"
                )
            if player.character_slug == "lemier" and r >= 4:
                warnings.append("蕾米埃尔 R4 全品质公开，前期信息差已被追平")
            if player.character_slug == "miyabi" and r <= 2:
                warnings.append(f"星见雅 R{r} 排空低阶品质中")
            if player.character_slug == "miyabi" and r >= 3:
                warnings.append("星见雅 R3 起已排空 C/B/A 只剩 S/Z，终局定价极准")
            if player.character_slug == "ellen" and r == 2:
                warnings.append("艾莲 R2 排空收藏纪念类轮廓")
            if player.character_slug == "ellen" and r >= 4:
                warnings.append("艾莲 R4 解锁 1/3 完整收藏品，高价品估价精准")
            if player.character_slug == "vivian" and r in (2, 3):
                warnings.append("薇薇安本轮选购后随机窃取 1 条他人私密/拍卖线索")
            if player.character_slug == "yeshunguang" and r <= 3:
                warnings.append("叶瞬光本回合排空随机品类（稳健推进）")

        # 铁律②: every player's personal-clue star tier is public.  Character
        # hard constraints tell us the floor they are allowed to buy, which is
        # exactly the kind of inference an opponent would make from the table.
        if player.character_slug:
            try:
                cons = derive_constraints(player.character_slug, r)
            except (KeyError, ValueError):
                cons = None
            if cons is not None and cons.personal_clue_min_stars:
                warnings.append(
                    f"个人线索星级公开：只买{cons.personal_clue_min_stars}★+"
                )

        deduped = list(dict.fromkeys(w for w in warnings if w))
        result.append(
            PlayerIntel(
                player.seat,
                player.character_slug,
                player.character_name,
                threat,
                deduped,
                archetype=archetype,
                snipe_risk=snipe_risk,
            )
        )
    return result
