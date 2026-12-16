from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple, Union
from pydantic import BaseModel, Field

QUALITY_LABELS: Dict[int, str] = {
    1: "C",
    2: "B",
    3: "A",
    4: "S",
    5: "Z",
}

LABEL_TO_QUALITY: Dict[str, int] = {v: k for k, v in QUALITY_LABELS.items()}

CATEGORY_NAMES: Dict[int, str] = {
    1: "战术装备",
    2: "工业物资",
    3: "珠宝饰品",
    4: "音像文件",
    5: "收藏纪念",
    6: "日用服饰",
}

NAME_TO_CATEGORY: Dict[str, int] = {v: k for k, v in CATEGORY_NAMES.items()}


class Collectible(BaseModel):
    item_id: int
    name: str
    value: int
    quality: int  # 1=C, 2=B, 3=A, 4=S, 5=Z
    category_id: int  # 1..6
    category_name: str
    shape_id: int
    rows: int  # shape_size[0]
    cols: int  # shape_size[1]
    occupied_cells: int


class BoardItem(BaseModel):
    """A revealed item or partial single-cell reveal on the 12x10 board."""

    r0: int
    c0: int
    r1: int  # inclusive
    c1: int  # inclusive
    has_outline: bool = True  # False for dashed single-cell partial reveals
    outline_kind: str = "grey"  # grey, white, colored, dashed
    quality: Optional[int] = None  # 1..5 or None if grey/unknown
    category_id: Optional[int] = None  # 1..6 or None if no icon
    is_full_info: bool = (
        False  # True if actual sprite is shown (not solid color + category icon)
    )
    exact_item_id: Optional[int] = None
    est_min: Optional[int] = None
    est_max: Optional[int] = None
    est_expected: Optional[int] = None
    est_note: str = ""

    @property
    def rows(self) -> int:
        return self.r1 - self.r0 + 1

    @property
    def cols(self) -> int:
        return self.c1 - self.c0 + 1

    @property
    def cells(self) -> int:
        return self.rows * self.cols


class StatRow(BaseModel):
    count: Optional[int] = None
    total_value: Optional[int] = None
    avg_value: Optional[float] = None
    total_cells: Optional[int] = None
    total_value_tolerance: float = 0.0
    avg_value_tolerance: float = 1.0


class AggregateClues(BaseModel):
    by_quality: Dict[int, StatRow] = Field(default_factory=dict)
    by_category: Dict[int, StatRow] = Field(default_factory=dict)
    by_cell_size: Dict[int, StatRow] = Field(default_factory=dict)
    total_items: Optional[int] = None
    highest_quality: Optional[int] = None
    highest_quality_cells: Optional[int] = None
    exhausted_qualities: List[int] = Field(default_factory=list)
    exhausted_categories: List[int] = Field(default_factory=list)
    ref_min: Optional[int] = None
    ref_max: Optional[int] = None
    raw_texts: List[str] = Field(default_factory=list)


class PlayerCandidate(BaseModel):
    """One of the top-4 character candidates for a seat."""

    slug: str
    name: str
    score: float = 0.0


class PlayerSlot(BaseModel):
    """A 1P..4P seat detected on the left player rail or the matching screen."""

    seat: int  # 1..4
    character_slug: Optional[str] = None
    character_name: Optional[str] = None
    threat_level: str = "medium"
    archetype: str = ""
    is_self: bool = False
    avatar_score: float = 0.0
    status_text: str = ""
    trait_badge: str = ""
    warnings: List[str] = Field(default_factory=list)
    top_candidates: List[PlayerCandidate] = Field(default_factory=list)
    manual_locked: bool = False
    # Which rail produced this seat: "confirm" (matching row) or "left" (in-game
    # rail).  The two crops score differently, so a wrong seat has to be
    # traceable to its source.
    match_source: str = ""


class ClueOffer(BaseModel):
    """One of the three buy/auction clue cards on the right side."""

    card_index: int = 1
    offer_type: str = "buy"  # buy, auction
    quality: Optional[int] = None
    category_id: Optional[int] = None
    shape: Optional[Tuple[int, int]] = None  # (rows, cols)
    price: int = 0
    current_bid: int = 0
    high_bid: int = 0
    # Button strip price: the next minimum raise, NEVER the current bid.
    next_bid: int = 0
    # Seats whose small badges remain to the right of the current price.
    prev_bidder_seats: List[int] = Field(default_factory=list)
    # How many times the per-card BID countdown was reset by a raise.
    timer_resets: int = 0
    leader: Optional[str] = None
    locked: bool = False
    timer_sec: Optional[float] = None
    text: str = ""
    # --- Structured protocol consumed by the Jev decision state ---------------
    # What the clue targets ("显示最高品质的藏品" -> highest_quality, ...).
    target_scope: Literal[
        "highest_quality",
        "random",
        "specific_quality",
        "specific_category",
        "specific_size",
        "unknown",
    ] = "unknown"
    # "S" / "收藏纪念" / 6 (cell count) / "2x2" (rows x cols).
    target_value: Optional[Union[str, int]] = None
    # How many items the clue reveals (1/2/3/4/6...). 0 when unreadable.
    reveal_count: int = 0
    # Dimensions revealed: full / quality / category / outline / cell_size.
    reveal_dims: List[str] = Field(default_factory=list)
    # Leading seat badge in the 线索拍卖 phase (1..4).  Seat 1 is self.
    current_bidder_seat: Optional[int] = None
    raw_text: str = ""
    # True once the card's buy/bid button reads sold/owned, used for the
    # player-behaviour event stream.
    purchased: bool = False

    @property
    def can_bid(self) -> bool:
        if self.offer_type != "auction":
            return False
        if self.locked:
            return False
        return self.timer_sec is None or self.timer_sec > 0


class BidRanking(BaseModel):
    rank: int
    player: str
    bid: int = 0
    is_self: bool = False
    # False when the seat badge could not be read; ``player`` then stays empty
    # instead of being faked from the rank ("1P" for whoever sits in 1st).
    player_verified: bool = False


class FinalBidState(BaseModel):
    rankings: List[BidRanking] = Field(default_factory=list)
    rank_bid_values: List[int] = Field(default_factory=list)
    my_bid: Optional[int] = None
    remaining_bids: int = 5
    max_bids: int = 5
    min_bid: Optional[int] = None
    step_options: List[int] = Field(default_factory=list)
    is_leading: bool = False
    # True when the confirm button reads 「请提高出价」, i.e. the game itself says
    # the pending bid is not enough.  Never inferred as False from OCR.
    must_raise: Optional[bool] = None
    timer_sec: Optional[float] = None
    phase: str = ""


class DebriefGroundTruth(BaseModel):
    """Ground truth read from the settlement/debrief screen."""

    outcome: Literal["won", "lost"]
    winner_name: str = ""
    box_value: int = 0
    winner_cost: int = 0
    winner_profit: int = 0
    player_pnls: Dict[str, int] = Field(default_factory=dict)
    quality_counts: Dict[int, int] = Field(default_factory=dict)
    # "high" when the count total matches the known board item count,
    # "low" when the seam split and the board disagree, "" when unknown.
    quality_counts_confidence: Literal["", "high", "low"] = ""
    is_complete: bool = False


class MatchEvent(BaseModel):
    """One observable game action, reconstructed from screen diffs only."""

    seq: int = 0
    round_num: int = 0
    phase: str = ""
    seat: int = 1
    character_slug: Optional[str] = None
    event_type: Literal[
        "buy_clue",
        "bid_clue",
        "lock_clue",
        "snipe_rush",
        "final_bid",
        "pass",
    ] = "pass"
    card_index: Optional[int] = None
    cost_delta: int = 0
    target_bid: Optional[int] = None
    is_self: bool = False


class PlayerBehaviorSummary(BaseModel):
    """Per-seat cross-round behaviour, aligned with the Jev state packet."""

    seat: int
    character_slug: Optional[str] = None
    spent_est: int = 0
    clues_won: int = 0
    sniped_rounds: List[int] = Field(default_factory=list)
    # Free-counter / steal-counter bookkeeping (pelios free clues, vivian
    # steals, fioni/severian bonus clues) so a later round knows what is spent.
    skill_counter: Dict[str, int] = Field(default_factory=dict)
    known_clue_count: int = 0


class MatchState(BaseModel):
    in_auction: bool = False
    screen_type: str = (
        "idle"  # idle, matching_confirm, board, clue_table, clue_log, debrief
    )
    round_num: int = 0
    phase: str = ""
    venue: str = "fuhao"  # dazhong, xingui, fuhao
    # 1P information head: readiness checks, response latency and balance.
    seat_ready: List[bool] = Field(default_factory=lambda: [False, False, False, False])
    seat_ready_elapsed_sec: List[Optional[float]] = Field(
        default_factory=lambda: [None, None, None, None]
    )
    player_balance: Optional[int] = None
    players: List[PlayerSlot] = Field(default_factory=list)
    sunk_cost: int = 0
    early_bid_cost: Optional[int] = None
    p1_trait_badge: str = ""
    round_offers: List[ClueOffer] = Field(default_factory=list)
    final_bid_state: Optional[FinalBidState] = None
    countdown_sec: Optional[float] = None
    board_items: List[BoardItem] = Field(default_factory=list)
    clues: AggregateClues = Field(default_factory=AggregateClues)
    debrief: Optional[DebriefGroundTruth] = None
    # Parse gate: how much the board/clue extraction can be trusted.
    parse_confidence: str = "high"  # high, medium, low
    parse_warnings: List[str] = Field(default_factory=list)
    dropped_blobs: int = 0
    dropped_blob_details: List[str] = Field(default_factory=list)
    suspect_items: int = 0
    last_updated: float = 0.0
    # Visual-diff accounting for the Jev state packet (never injected input).
    events: List[MatchEvent] = Field(default_factory=list)
    behavior: List[PlayerBehaviorSummary] = Field(default_factory=list)

    def to_jev_packet(
        self,
        max_events: int = 80,
        opponent_posteriors: Optional[Dict[int, Dict[str, float]]] = None,
        s2_quantiles: Optional[Dict[str, float]] = None,
    ) -> "JevStatePacket":
        seat_chars: List[Optional[str]] = [None, None, None, None]
        for slot in self.players:
            if 1 <= slot.seat <= 4:
                seat_chars[slot.seat - 1] = slot.character_slug
        behavior = list(self.behavior)
        seen = {b.seat for b in behavior}
        for slot in self.players:
            if slot.seat not in seen:
                behavior.append(
                    PlayerBehaviorSummary(
                        seat=slot.seat,
                        character_slug=slot.character_slug,
                    )
                )
        behavior.sort(key=lambda b: b.seat)
        solid = [b for b in self.board_items if b.has_outline]
        dashed = [b for b in self.board_items if not b.has_outline]
        grey_big = [
            b
            for b in self.board_items
            if b.has_outline
            and b.quality is None
            and (b.r1 - b.r0 + 1) * (b.c1 - b.c0 + 1) > 1
        ]
        by_quality: Dict[str, int] = {}
        by_category: Dict[str, int] = {}
        for item in self.board_items:
            if item.quality is not None:
                key = QUALITY_LABELS.get(item.quality, str(item.quality))
                by_quality[key] = by_quality.get(key, 0) + 1
            if item.category_id is not None:
                cname = CATEGORY_NAMES.get(item.category_id, str(item.category_id))
                by_category[cname] = by_category.get(cname, 0) + 1
        known_value = sum(
            int(round(item.est_expected or 0))
            for item in self.board_items
            if item.is_full_info or item.exact_item_id is not None
        )
        by_cell_size_counts: Dict[str, int] = {}
        for item in self.board_items:
            sz_key = str(item.cells if item.has_outline else 1)
            by_cell_size_counts[sz_key] = by_cell_size_counts.get(sz_key, 0) + 1
        by_cell_size_serialized = {
            k: v.model_dump() if hasattr(v, "model_dump") else v
            for k, v in self.clues.by_cell_size.items()
        }
        detected_cells = int(
            sum(b.cells if b.has_outline else 1 for b in self.board_items)
        )
        # 10 rows x 12 cols integer encoding shared with SimEngineV2:
        # 0=unrevealed, 1=dashed, 2=solid unknown quality, 3..7=C..Z, 8..12=full info C..Z
        board_grid: List[List[int]] = [[0] * 12 for _ in range(10)]
        for item in self.board_items:
            if not item.has_outline:
                code = 1
            elif item.quality is None:
                code = 2
            elif item.is_full_info or item.exact_item_id is not None:
                code = 7 + max(1, min(5, int(item.quality)))
            else:
                code = 2 + max(1, min(5, int(item.quality)))
            r_start = max(0, min(9, int(item.r0)))
            r_end = max(r_start, min(9, int(item.r1)))
            c_start = max(0, min(11, int(item.c0)))
            c_end = max(c_start, min(11, int(item.c1)))
            for r in range(r_start, r_end + 1):
                for c in range(c_start, c_end + 1):
                    if code > board_grid[r][c]:
                        board_grid[r][c] = code
        posteriors_copy: Dict[int, Dict[str, float]] = {
            int(seat): {str(k): float(v) for k, v in styles.items()}
            for seat, styles in (opponent_posteriors or {}).items()
        }
        quantiles_copy: Dict[str, float] = {
            str(k): float(v) for k, v in (s2_quantiles or {}).items()
        }
        final_top = 0
        final_bids_left = 5
        if self.final_bid_state is not None:
            final_bids_left = int(self.final_bid_state.remaining_bids)
            top_candidates = [int(self.final_bid_state.my_bid or 0)]
            top_candidates.extend(
                int(r.bid or 0) for r in (self.final_bid_state.rankings or [])
            )
            top_candidates.extend(
                int(v or 0) for v in (self.final_bid_state.rank_bid_values or [])
            )
            final_top = max(top_candidates) if top_candidates else 0
        board_summary: Dict[str, Any] = {
            "items_detected": len(self.board_items),
            "solid_items": len(solid),
            "dashed_items": len(dashed),
            "grey_big_items": len(grey_big),
            "full_info_items": len([b for b in self.board_items if b.is_full_info]),
            "known_value": known_value,
            "by_quality": by_quality,
            "by_category": by_category,
            "by_cell_size": by_cell_size_serialized,
            "by_cell_size_counts": by_cell_size_counts,
            "exhausted_qualities": list(self.clues.exhausted_qualities),
            "exhausted_categories": list(self.clues.exhausted_categories),
            "total_items": int(self.clues.total_items or 0),
            "total_cells": int(sum(b.cells for b in self.board_items)),
            "detected_cells": detected_cells,
        }
        return JevStatePacket(
            seat_characters=seat_chars,
            venue=self.venue,
            round_num=self.round_num,
            phase=self.phase,
            sunk_cost=self.sunk_cost,
            ref_min=self.clues.ref_min,
            ref_max=self.clues.ref_max,
            board_summary=board_summary,
            board_grid=board_grid,
            opponent_posteriors=posteriors_copy,
            s2_quantiles=quantiles_copy,
            final_top=final_top,
            final_bids_left=final_bids_left,
            players_behavior=behavior,
            clue_offers=list(self.round_offers),
            recent_events=list(self.events[-max_events:]),
            parse_confidence=self.parse_confidence,
            warnings=list(self.parse_warnings),
            timestamp=self.last_updated,
        )


class JevStatePacket(BaseModel):
    """Fixed-order state handed to Jev / the offline simulator."""

    seat_characters: List[Optional[str]] = Field(
        default_factory=lambda: [None, None, None, None]
    )
    venue: str = "fuhao"
    round_num: int = 0
    phase: str = ""
    sunk_cost: int = 0
    ref_min: Optional[int] = None
    ref_max: Optional[int] = None
    board_summary: Dict[str, Any] = Field(default_factory=dict)
    board_grid: List[List[int]] = Field(default_factory=list)
    opponent_posteriors: Dict[int, Dict[str, float]] = Field(default_factory=dict)
    s2_quantiles: Dict[str, float] = Field(default_factory=dict)
    final_top: int = 0
    final_bids_left: int = 5
    players_behavior: List[PlayerBehaviorSummary] = Field(default_factory=list)
    clue_offers: List[ClueOffer] = Field(default_factory=list)
    recent_events: List[MatchEvent] = Field(default_factory=list)
    parse_confidence: str = "high"
    warnings: List[str] = Field(default_factory=list)
    timestamp: float = 0.0
    # Human-readable action hint, filled by advisor callers.
    suggested_action: str = ""


class ItemEstimate(BaseModel):
    r0: int
    c0: int
    r1: int
    c1: int
    has_outline: bool
    quality: Optional[int]
    category_id: Optional[int]
    candidate_count: int
    min_value: int
    max_value: int
    mean_value: float
    sample_names: List[str] = Field(default_factory=list)
    allowed_shapes: List[Tuple[int, int]] = Field(default_factory=list)


class HistogramBin(BaseModel):
    low: int
    high: int
    prob: float


class PredictionResult(BaseModel):
    expected_total: float
    median_total: float
    p10: float
    p25: float
    p75: float
    p90: float
    known_expected: float
    known_min: int
    known_max: int
    unknown_expected: float
    estimated_total_cells: float
    revealed_cells: int
    unknown_cells: float
    recommended_bid_safe: int
    recommended_bid_fair: int
    simulations: int
    effective_sample_size: float
    item_estimates: List[ItemEstimate] = Field(default_factory=list)
    histogram: List[HistogramBin] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)

    @property
    def p50(self) -> float:
        """Median alias kept for policy/reporting code."""
        return self.median_total
