"""Visual-diff accounting for the 1P~4P behaviour stream.

The tracker never injects input, so every event has to be reconstructed from
what changed on screen: the accumulated ``本局投入`` pill, a clue card turning
into its sold state, and the leading-seat badge in the clue auction.  This
module keeps that bookkeeping separate from the pixel parser so the exact same
logic can be unit-tested and replayed by the offline simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .hero_skills import canonical_slug
from .models import ClueOffer, MatchEvent, PlayerBehaviorSummary

# Characters whose skills create extra clues; the counters are consumed by the
# advisor and exported in the Jev state packet.
SKILL_COUNTER_DEFAULTS: Dict[str, Dict[str, int]] = {
    "pelios": {"free_clues_total": 3, "free_clues_used": 0},
    "vivian": {"clues_stolen": 0},
    "fioni": {"snipe_bonus_clues": 0, "extra_buys_used": 0},
    "severian": {"auction_win_bonus_full_items": 0},
}


def _slug(value: Optional[str]) -> Optional[str]:
    return canonical_slug(value)


@dataclass
class BehaviorAccountant:
    """Accumulate MatchEvents and per-seat summaries across frames."""

    events: List[MatchEvent] = field(default_factory=list)
    summaries: Dict[int, PlayerBehaviorSummary] = field(default_factory=dict)
    seq: int = 0
    prev_sunk: int = 0
    prev_offers: Dict[int, dict] = field(default_factory=dict)
    last_round: int = 0
    last_phase: str = ""

    def reset(self) -> None:
        self.events = []
        self.summaries = {}
        self.seq = 0
        self.prev_sunk = 0
        self.prev_offers = {}
        self.last_round = 0
        self.last_phase = ""

    def _summary(
        self, seat: int, character_slug: Optional[str]
    ) -> PlayerBehaviorSummary:
        seat = max(1, min(4, int(seat)))
        row = self.summaries.get(seat)
        if row is None:
            row = PlayerBehaviorSummary(seat=seat, character_slug=character_slug)
            slug = _slug(character_slug)
            if slug in SKILL_COUNTER_DEFAULTS:
                row.skill_counter = dict(SKILL_COUNTER_DEFAULTS[slug])
            self.summaries[seat] = row
        elif character_slug and not row.character_slug:
            row.character_slug = character_slug
            slug = _slug(character_slug)
            if slug in SKILL_COUNTER_DEFAULTS:
                row.skill_counter = dict(SKILL_COUNTER_DEFAULTS[slug])
        return row

    def _emit(
        self,
        *,
        round_num: int,
        phase: str,
        seat: int,
        character_slug: Optional[str],
        event_type: str,
        card_index: Optional[int] = None,
        cost_delta: int = 0,
        target_bid: Optional[int] = None,
    ) -> MatchEvent:
        self.seq += 1
        event = MatchEvent(
            seq=self.seq,
            round_num=int(round_num or 0),
            phase=phase or "",
            seat=int(seat),
            character_slug=character_slug,
            event_type=event_type,
            card_index=card_index,
            cost_delta=int(cost_delta or 0),
            target_bid=target_bid,
            is_self=(int(seat) == 1),
        )
        self.events.append(event)
        row = self._summary(seat, character_slug)
        if cost_delta:
            row.spent_est += int(cost_delta)
        if event_type in ("buy_clue", "snipe_rush"):
            row.clues_won += 1
            row.known_clue_count += 1
        elif event_type in ("bid_clue", "lock_clue"):
            row.known_clue_count += 1
        slug = _slug(character_slug)
        if event_type == "snipe_rush" and slug == "fioni":
            row.skill_counter["snipe_bonus_clues"] = (
                row.skill_counter.get("snipe_bonus_clues", 0) + 2
            )
        if event_type == "buy_clue" and slug == "pelios":
            used = row.skill_counter.get("free_clues_used", 0)
            total = row.skill_counter.get("free_clues_total", 3)
            row.skill_counter["free_clues_used"] = min(total, used + 1)
        if event_type == "bid_clue" and slug == "severian" and target_bid:
            row.skill_counter["auction_win_bonus_full_items"] = (
                row.skill_counter.get("auction_win_bonus_full_items", 0) + 2
            )
        if int(round_num or 0) in (2, 3) and slug == "vivian":
            row.skill_counter["clues_stolen"] = (
                row.skill_counter.get("clues_stolen", 0) + 1
            )
        return event

    def observe(
        self,
        *,
        round_num: int,
        phase: str,
        offers: Sequence[ClueOffer],
        sunk_cost: int,
        seat_characters: Optional[Sequence[Optional[str]]] = None,
        snipe_seat: Optional[int] = None,
    ) -> List[MatchEvent]:
        """Consume one parsed frame and return any newly emitted events."""
        chars: List[Optional[str]] = list(seat_characters or [None, None, None, None])
        chars = (chars + [None, None, None, None])[:4]
        for seat in range(1, 5):
            self._summary(seat, chars[seat - 1])

        new_events: List[MatchEvent] = []

        if round_num > self.last_round:
            # One public clue is revealed to every seat at the start of a round.
            for seat in range(1, 5):
                if self.last_round > 0:
                    self._summary(seat, chars[seat - 1]).known_clue_count += 1
            self.last_round = round_num

        sunk = int(sunk_cost or 0)
        delta = sunk - self.prev_sunk
        if delta > 0 and sunk > 0:
            seat = 1
            event_type = "buy_clue"
            if phase in ("最终拍卖", "出价阶段"):
                event_type = "final_bid"
            elif phase == "抢拍阶段":
                event_type = "snipe_rush"
            elif phase == "线索拍卖":
                event_type = "bid_clue"
            card_index = self._card_for_amount(offers, delta)
            new_events.append(
                self._emit(
                    round_num=round_num,
                    phase=phase,
                    seat=seat,
                    character_slug=chars[0],
                    event_type=event_type,
                    card_index=card_index,
                    cost_delta=delta,
                    target_bid=sunk if event_type == "final_bid" else None,
                )
            )
            self.prev_sunk = sunk
        elif sunk < self.prev_sunk:
            self.prev_sunk = sunk

        if phase == "抢拍阶段" and snipe_seat and phase != self.last_phase:
            seat = max(1, min(4, int(snipe_seat)))
            new_events.append(
                self._emit(
                    round_num=round_num,
                    phase=phase,
                    seat=seat,
                    character_slug=chars[seat - 1],
                    event_type="snipe_rush",
                )
            )

        for offer in offers:
            prev = self.prev_offers.get(offer.card_index, {})
            leader = offer.current_bidder_seat
            if leader is not None and 1 <= leader <= 4:
                changed_leader = prev.get("leader") != leader
                new_bid = offer.current_bid and offer.current_bid != prev.get("bid")
                if changed_leader or (new_bid and leader != 1):
                    new_events.append(
                        self._emit(
                            round_num=round_num,
                            phase=phase,
                            seat=leader,
                            character_slug=chars[leader - 1],
                            event_type="bid_clue",
                            card_index=offer.card_index,
                            target_bid=offer.current_bid or offer.high_bid or None,
                        )
                    )
            if offer.locked and not prev.get("locked") and leader is not None:
                new_events.append(
                    self._emit(
                        round_num=round_num,
                        phase=phase,
                        seat=leader,
                        character_slug=chars[leader - 1],
                        event_type="lock_clue",
                        card_index=offer.card_index,
                        target_bid=offer.current_bid or None,
                    )
                )
            if offer.purchased and not prev.get("purchased"):
                buyer = leader or 1
                new_events.append(
                    self._emit(
                        round_num=round_num,
                        phase=phase,
                        seat=buyer,
                        character_slug=chars[buyer - 1],
                        event_type="buy_clue",
                        card_index=offer.card_index,
                        cost_delta=0 if buyer != 1 else offer.price,
                        target_bid=offer.high_bid or None,
                    )
                )
            self.prev_offers[offer.card_index] = {
                "leader": leader,
                "bid": offer.current_bid,
                "locked": offer.locked,
                "purchased": offer.purchased,
            }

        self.last_phase = phase
        self.events = self.events[-400:]
        return new_events

    @staticmethod
    def _card_for_amount(offers: Sequence[ClueOffer], amount: int) -> Optional[int]:
        if not offers or amount <= 0:
            return None
        best = min(
            offers,
            key=lambda o: abs((o.current_bid or o.high_bid or o.price or 0) - amount),
        )
        ref = best.current_bid or best.high_bid or best.price or 0
        if ref and abs(ref - amount) <= max(1000, int(ref * 0.35)):
            return best.card_index
        return None

    def behavior_rows(self) -> List[PlayerBehaviorSummary]:
        return [self.summaries[seat] for seat in sorted(self.summaries)]
