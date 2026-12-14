"""Offline self-play simulator (R1~R5) for Jev state-packet training.

No screen, no OCR and no input injection: the engine samples a board from the
same 355-item catalog, plays the four clue rounds under the official venue
economics, and settles the final auction with the 25% overpay dividend rule.
``eval_counterfactual`` labels candidate actions with 10 normalized buckets, so
a snapshot can later be graded either by this rule-based teacher or by a live
Colab model (``teacher_live_mode``).

Usage:
    .venv\\Scripts\\python.exe research/sim_selfplay.py --matches 10 \\
        --out tests/scratch_sim.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zzz_auction.behavior import SKILL_COUNTER_DEFAULTS
from zzz_auction.catalog import Collectible, CollectibleCatalog
from zzz_auction.hero_skills import (
    apply_round_start,
    auction_bonus_items,
    canonical_slug,
    free_clue_budget,
    personal_min_stars,
)
from zzz_auction.models import (
    CATEGORY_NAMES,
    QUALITY_LABELS,
    ClueOffer,
    JevStatePacket,
    MatchEvent,
    PlayerBehaviorSummary,
)
from zzz_auction.policy import VenueEconomics, dividend, load_venue_economics

PROFILE_FACTORS: Dict[str, Dict[str, float]] = {
    "aggressive": {"bid": 1.25, "final": 1.05, "snipe_p": 0.30, "buy_p": 0.72},
    "balanced": {"bid": 1.00, "final": 0.85, "snipe_p": 0.15, "buy_p": 0.58},
    "conservative": {"bid": 0.72, "final": 0.65, "snipe_p": 0.05, "buy_p": 0.40},
    "sniper": {"bid": 1.10, "final": 0.95, "snipe_p": 0.45, "buy_p": 0.50},
}

CLUE_DIMS = ("quality", "category", "outline", "cell_size", "full")


ALL_CHARACTERS: Tuple[str, ...] = (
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


def load_calibrated_priors(priors_path: Optional[Path]) -> List[Dict[str, object]]:
    """Load opponent_profiles from calibrated_priors.json (isolation: never mutates catalog)."""
    if not priors_path or not Path(priors_path).exists():
        return []
    raw = json.loads(Path(priors_path).read_text(encoding="utf-8"))
    profiles = raw.get("opponent_profiles") or []
    return [p for p in profiles if isinstance(p, dict) and p.get("id")]


def _register_priors_profiles(
    profiles: Sequence[Dict[str, object]],
) -> List[Tuple[str, float]]:
    weighted: List[Tuple[str, float]] = []
    for p in profiles:
        pid = str(p["id"])
        PROFILE_FACTORS[pid] = {
            "bid": float(p.get("clue_auction_chase_ratio", 1.0)),
            "final": float(p.get("r5_chase_ceiling_mult", 0.95)),
            "snipe_p": min(0.85, max(0.02, float(p.get("snipe_rush_prob", 0.2)) * 0.6)),
            "buy_p": float(p.get("clue_buy_aggressiveness", 0.6)),
        }
        weighted.append((pid, max(0.01, float(p.get("population_weight", 0.1)))))
    return weighted


@dataclass
class SimConfig:
    venue: str = "fuhao"
    seed: int = 7
    seat_characters: List[str] = field(
        default_factory=lambda: ["miyabi", "lemier", "vivian", "fioni"]
    )
    opponent_profiles: Dict[int, str] = field(
        default_factory=lambda: {2: "balanced", 3: "aggressive", 4: "sniper"}
    )
    teacher_live_mode: bool = False
    rounds: int = 5  # R1~R4 clue rounds, R5 final auction
    num_items: int = 18
    rollouts: int = 4

    def __post_init__(self) -> None:
        # Canonical hero slugs are pelios/severian; legacy pelloy/perois/seve/
        # ju_fufu names stay accepted through ``canonical_slug`` aliases.
        self.seat_characters = [
            canonical_slug(slug) or slug for slug in self.seat_characters
        ]


@dataclass
class _Runtime:
    rng: random.Random
    config: SimConfig
    econ: VenueEconomics
    items: List[Collectible]
    true_value: int
    ref_min: int
    ref_max: int
    round_num: int = 1
    phase: str = "线索购买"
    sunk_cost: int = 0
    clue_spend: int = 0
    snipe_cost: int = 0
    final_bid: int = 0
    final_bids_left: int = 5
    final_top: int = 0
    final_leader_seat: Optional[int] = None
    opp_caps: Dict[int, int] = field(default_factory=dict)
    offers: List[ClueOffer] = field(default_factory=list)
    events: List[MatchEvent] = field(default_factory=list)
    behavior: Dict[int, PlayerBehaviorSummary] = field(default_factory=dict)
    exhausted_qualities: List[int] = field(default_factory=list)
    exhausted_categories: List[int] = field(default_factory=list)
    revealed_indices: set[int] = field(default_factory=set)
    full_revealed_indices: set[int] = field(default_factory=set)
    bought_round: int = 0
    seq: int = 0
    clues_won: int = 0
    free_clues_used: int = 0
    done: bool = False
    info: Dict[str, object] = field(default_factory=dict)


class SimMatchEngine:
    """Deterministic (seeded) rule engine implementing the Jev packet contract."""

    def __init__(
        self,
        catalog: Optional[CollectibleCatalog] = None,
        config: Optional[SimConfig] = None,
    ) -> None:
        self.catalog = catalog or CollectibleCatalog(
            venue=(config or SimConfig()).venue
        )
        self.teacher_callback: Optional[
            Callable[[JevStatePacket, int], Optional[Dict[str, object]]]
        ] = None
        self.rt: _Runtime = None  # type: ignore[assignment]
        self.reset(config or SimConfig())

    # ---------------------------------------------------------------- setup
    def set_teacher_callback(
        self,
        callback: Optional[
            Callable[[JevStatePacket, int], Optional[Dict[str, object]]]
        ],
    ) -> None:
        """Hook for teacher_live_mode: return an opponent action dict or None."""
        self.teacher_callback = callback

    def reset(self, config: SimConfig) -> JevStatePacket:
        config = copy.deepcopy(config)
        if config.venue not in ("dazhong", "xingui", "fuhao"):
            config.venue = "fuhao"
        self.catalog.set_venue(config.venue)
        econ = load_venue_economics(config.venue)
        rng = random.Random(int(config.seed))
        weights = [self.catalog.item_weight(item) for item in self.catalog.items]
        items = rng.choices(
            self.catalog.items, weights=weights, k=max(6, config.num_items)
        )
        true_value = int(sum(item.value for item in items))
        # Observable venue item quantiles (independent of true_value, realistic board prior)
        cat_vals = sorted(int(it.value) for it in self.catalog.items)
        n_cat = max(1, len(cat_vals))
        unit_q25 = cat_vals[int(0.25 * (n_cat - 1))]
        unit_q75 = cat_vals[int(0.75 * (n_cat - 1))]
        ref_min = max(int(econ.final_min_bid), int(len(items) * unit_q25))
        ref_max = max(ref_min + 50_000, int(len(items) * unit_q75))
        behavior = {}
        for seat in range(1, 5):
            slug = (
                config.seat_characters[seat - 1]
                if seat - 1 < len(config.seat_characters)
                else None
            )
            behavior[seat] = PlayerBehaviorSummary(seat=seat, character_slug=slug)
            if slug in SKILL_COUNTER_DEFAULTS:
                behavior[seat].skill_counter = dict(SKILL_COUNTER_DEFAULTS[slug])
        self.rt = _Runtime(
            rng=rng,
            config=config,
            econ=econ,
            items=items,
            true_value=true_value,
            ref_min=ref_min,
            ref_max=ref_max,
            behavior=behavior,
        )
        self.rt.phase = "线索购买"
        self._enter_round(1)
        return self._packet()

    # --------------------------------------------------------------- helpers
    def _slug(self, seat: int) -> Optional[str]:
        chars = self.rt.config.seat_characters
        return chars[seat - 1] if seat - 1 < len(chars) else None

    def _seat_of_slug(self, slug: str) -> int:
        for seat in range(1, 5):
            if self._slug(seat) == slug:
                return seat
        return 4

    def _profile(self, seat: int) -> str:
        profile = self.rt.config.opponent_profiles.get(seat, "balanced")
        return profile if profile in PROFILE_FACTORS else "balanced"

    def _emit(
        self,
        event_type: str,
        seat: int,
        *,
        cost: int = 0,
        card_index: Optional[int] = None,
        target_bid: Optional[int] = None,
    ) -> MatchEvent:
        self.rt.seq += 1
        event = MatchEvent(
            seq=self.rt.seq,
            round_num=self.rt.round_num,
            phase=self.rt.phase,
            seat=int(seat),
            character_slug=self._slug(seat),
            event_type=event_type,
            card_index=card_index,
            cost_delta=int(cost),
            target_bid=target_bid,
            is_self=(int(seat) == 1),
        )
        self.rt.events.append(event)
        row = self.rt.behavior[seat]
        if cost:
            row.spent_est += int(cost)
        if event_type in ("buy_clue", "snipe_rush"):
            row.clues_won += 1
            row.known_clue_count += 1
            if self._slug(seat) == "fioni" and event_type == "snipe_rush":
                row.skill_counter["snipe_bonus_clues"] = (
                    row.skill_counter.get("snipe_bonus_clues", 0) + 2
                )
        elif event_type in ("bid_clue", "lock_clue"):
            row.known_clue_count += 1
        return event

    def _reveal_from_offer(
        self, offer: Optional[ClueOffer], extra_full: int = 0
    ) -> None:
        """Reveal hidden board items matching an acquired clue offer (observable progress)."""
        items = self.rt.items
        unrevealed = [i for i in range(len(items)) if i not in self.rt.revealed_indices]
        if not unrevealed and extra_full <= 0:
            return
        count = int(offer.reveal_count or 1) if offer is not None else 1
        scope = str(offer.target_scope or "random") if offer is not None else "random"
        tval = str(offer.target_value or "") if offer is not None else ""
        dims = list(offer.reveal_dims or []) if offer is not None else ["full"]
        is_full = ("full" in dims) or (len(dims) >= 2)

        def _score_cand(idx: int) -> Tuple[int, float]:
            it = items[idx]
            match = 0
            if scope == "highest_quality":
                match = int(it.quality)
            elif scope == "specific_quality" and QUALITY_LABELS.get(it.quality) == tval:
                match = 10
            elif scope == "specific_category" and str(it.category_id) == tval:
                match = 10
            elif scope == "specific_size" and str(it.occupied_cells) == tval:
                match = 10
            return (match, self.rt.rng.random())

        ranked = sorted(unrevealed, key=_score_cand, reverse=True)
        chosen = ranked[: max(1, count)]
        for idx in chosen:
            self.rt.revealed_indices.add(idx)
            if is_full:
                self.rt.full_revealed_indices.add(idx)
        if extra_full > 0:
            not_full = [
                i for i in range(len(items)) if i not in self.rt.full_revealed_indices
            ]
            self.rt.rng.shuffle(not_full)
            for idx in not_full[:extra_full]:
                self.rt.revealed_indices.add(idx)
                self.rt.full_revealed_indices.add(idx)
        known_val = sum(items[i].value for i in self.rt.full_revealed_indices)
        # Recompute tight observable [ref_min, ref_max] from revealed full/outline items + remaining cell budget
        outline_only = self.rt.revealed_indices - self.rt.full_revealed_indices
        rem_items = max(0, len(items) - len(self.rt.full_revealed_indices))
        cat_vals = sorted(int(it.value) for it in self.catalog.items)
        n_cat = max(1, len(cat_vals))
        q25 = cat_vals[int(0.25 * (n_cat - 1))]
        q75 = cat_vals[int(0.75 * (n_cat - 1))]
        if outline_only:
            out_min, out_max = 0, 0
            for idx in outline_only:
                q_matches = [
                    int(it.value)
                    for it in self.catalog.items
                    if it.quality == items[idx].quality
                ]
                out_min += min(q_matches) if q_matches else q25
                out_max += max(q_matches) if q_matches else q75
            unknown_rem = max(0, len(items) - len(self.rt.revealed_indices))
            self.rt.ref_min = max(
                self.rt.ref_min, int(known_val + out_min + unknown_rem * q25 * 0.85)
            )
            self.rt.ref_max = max(
                self.rt.ref_min + 10_000,
                min(
                    self.rt.ref_max, int(known_val + out_max + unknown_rem * q75 * 1.15)
                ),
            )
        elif known_val > 0:
            self.rt.ref_min = max(
                self.rt.ref_min, int(known_val + rem_items * q25 * 0.85)
            )
            self.rt.ref_max = max(
                self.rt.ref_min + 10_000,
                min(self.rt.ref_max, int(known_val + rem_items * q75 * 1.15)),
            )

    def _apply_skills(self, round_num: int) -> None:
        notes = apply_round_start(
            self._slug(1),
            round_num,
            self.rt.exhausted_qualities,
            self.rt.exhausted_categories,
        )
        self.rt.info.setdefault("skill_notes", []).extend(notes)

    def _make_offers(self, offer_type: str) -> List[ClueOffer]:
        rng = self.rt.rng
        econ = self.rt.econ
        offers: List[ClueOffer] = []
        for index in range(1, 4):
            scope = rng.choice(
                [
                    "highest_quality",
                    "random",
                    "specific_quality",
                    "specific_category",
                    "specific_size",
                ]
            )
            target_value: object = None
            if scope == "specific_quality":
                quality = rng.choice([1, 2, 3, 4, 5])
                target_value = QUALITY_LABELS[quality]
            elif scope == "specific_category":
                target_value = str(rng.choice([1, 2, 3, 4, 5, 6]))
            elif scope == "specific_size":
                target_value = str(rng.choice([1, 2, 4, 6, 9]))
            dims = rng.choice(
                [
                    ["quality"],
                    ["category"],
                    ["outline"],
                    ["cell_size"],
                    ["quality", "category"],
                    ["full"],
                ]
            )
            count = rng.choice([1, 1, 2, 3, 4])
            price = int(econ.clue_buy_cost)
            text = (
                f"显示{count}件{'随机' if scope == 'random' else ''}藏品的"
                + "+".join(dims)
            )
            offers.append(
                ClueOffer(
                    card_index=index,
                    offer_type="auction" if offer_type == "auction" else "buy",
                    quality=rng.choice([3, 4, 4, 5]),
                    price=price,
                    current_bid=price if offer_type == "auction" else 0,
                    high_bid=price if offer_type == "auction" else 0,
                    timer_sec=None,
                    target_scope=scope,
                    target_value=target_value,
                    reveal_count=count,
                    reveal_dims=dims,
                    text=text,
                    raw_text=text,
                )
            )
        return offers

    def _enter_round(self, round_num: int) -> None:
        self.rt.round_num = round_num
        self.rt.phase = "线索购买"
        self.rt.bought_round = 0
        self._apply_skills(round_num)
        self.rt.offers = self._make_offers("buy")
        # Opponents buy their personal clue when their profile says so.
        for seat in range(2, 5):
            profile = PROFILE_FACTORS[self._profile(seat)]
            if self.rt.rng.random() < profile["buy_p"]:
                cost = self.rt.econ.clue_buy_cost
                self._emit("buy_clue", seat, cost=cost, card_index=1)

    def _enter_final(self) -> None:
        self.rt.round_num = self.rt.config.rounds
        self.rt.phase = "最终拍卖"
        self.rt.offers = []
        self.rt.final_bids_left = 5
        self.rt.final_bid = 0
        mid = (self.rt.ref_min + self.rt.ref_max) / 2.0
        caps: Dict[int, int] = {}
        for seat in range(2, 5):
            factor = PROFILE_FACTORS[self._profile(seat)]["final"]
            caps[seat] = int(mid * factor * self.rt.rng.uniform(0.9, 1.1))
        self.rt.opp_caps = caps
        # Opening opponent bid if any opponent values above final_min_bid
        min_open = int(self.rt.econ.final_min_bid)
        eager = [s for s, c in caps.items() if c >= min_open]
        if eager:
            opener = self.rt.rng.choice(eager)
            self.rt.final_top = min_open
            self.rt.final_leader_seat = opener
            self._emit("final_bid", opener, cost=0, target_bid=min_open)
        else:
            self.rt.final_top = 0
            self.rt.final_leader_seat = None

    def _maybe_opponent_snipe(self) -> bool:
        if self.rt.round_num >= self.rt.config.rounds:
            return False
        for seat in range(2, 5):
            profile = PROFILE_FACTORS[self._profile(seat)]
            chance = profile["snipe_p"]
            if self._slug(seat) == "fioni":
                chance += 0.25
            if self.rt.rng.random() < chance:
                cost = int(self.rt.econ.early_bid_costs.get(self.rt.round_num, 0) or 0)
                self.rt.phase = "抢拍阶段"
                self._emit("snipe_rush", seat, cost=cost, target_bid=cost)
                if self._slug(seat) == "fioni":
                    self.rt.behavior[seat].skill_counter["snipe_bonus_clues"] = (
                        self.rt.behavior[seat].skill_counter.get("snipe_bonus_clues", 0)
                        + 2
                    )
                self._enter_final()
                return True
        return False

    # ------------------------------------------------------------------ step
    def step(
        self, action: Dict[str, object]
    ) -> Tuple[JevStatePacket, bool, Dict[str, object]]:
        if self.rt.done:
            return self._packet(), True, dict(self.rt.info)
        kind = str(action.get("type", "pass"))
        if kind == "buy":
            self._action_buy(action)
        elif kind == "bid_step":
            self._action_bid(action)
        elif kind == "snipe":
            self._action_snipe(action)
        elif kind == "final_bid":
            self._action_final_bid(action)
        else:
            self._action_pass()
        return self._packet(), self.rt.done, dict(self.rt.info)

    def _action_buy(self, action: Dict[str, object]) -> None:
        if self.rt.phase != "线索购买" or self.rt.bought_round == self.rt.round_num:
            self._action_pass()
            return
        card_index = int(action.get("card_index") or 1)
        offer = next(
            (o for o in self.rt.offers if o.card_index == card_index),
            self.rt.offers[0] if self.rt.offers else None,
        )
        if offer is None:
            self._action_pass()
            return
        slug = self._slug(1)
        min_stars = personal_min_stars(slug)
        if min_stars and int(offer.quality or 0) < min_stars:
            self.rt.info["last_error"] = f"角色硬约束：只买 {min_stars}★+ 线索"
            self._action_pass()
            return
        free_left = free_clue_budget(slug, self.rt.free_clues_used)
        cost = 0 if free_left > 0 else int(offer.price or self.rt.econ.clue_buy_cost)
        if free_left > 0:
            self.rt.free_clues_used += 1
        self.rt.clue_spend += cost
        self.rt.sunk_cost += cost
        self.rt.bought_round = self.rt.round_num
        self._emit("buy_clue", 1, cost=cost, card_index=card_index)
        extra = auction_bonus_items(slug)
        if extra:
            self.rt.info["last_bonus_full_items"] = extra
        self._reveal_from_offer(offer, extra_full=extra)
        # Auction phase follows the personal purchase directly in this model.
        self.rt.phase = "线索拍卖"
        self.rt.offers = [
            offer.model_copy(
                update={
                    "offer_type": "auction",
                    "current_bid": int(self.rt.econ.clue_buy_cost),
                    "high_bid": int(self.rt.econ.clue_buy_cost),
                }
            )
            for offer in self._make_offers("auction")
        ]

    def _action_bid(self, action: Dict[str, object]) -> None:
        if self.rt.phase != "线索拍卖" or not self.rt.offers:
            self._action_pass()
            return
        card_index = int(action.get("card_index") or 1)
        offer = next(
            (o for o in self.rt.offers if o.card_index == card_index),
            self.rt.offers[0],
        )
        amount = int(
            action.get("amount") or offer.current_bid or self.rt.econ.clue_buy_cost
        )
        amount = max(amount, int(offer.current_bid or 0))
        profile = PROFILE_FACTORS[self._profile(3)]
        grade = 40_000 + 20_000 * int(offer.quality or 3)
        opponent_bid = int(grade * profile["bid"] * self.rt.rng.uniform(0.8, 1.2))
        if amount > opponent_bid:
            self.rt.clue_spend += amount
            self.rt.sunk_cost += amount
            self.rt.clues_won += 1
            self._emit(
                "buy_clue", 1, cost=amount, card_index=card_index, target_bid=amount
            )
            bonus = auction_bonus_items(self._slug(1))
            if bonus:
                self.rt.info["last_bonus_full_items"] = bonus
            self._reveal_from_offer(offer, extra_full=bonus)
        else:
            winner = self._seat_of_slug("fioni") if self._slug(3) == "fioni" else 3
            self._emit(
                "bid_clue",
                winner,
                cost=0,
                card_index=card_index,
                target_bid=opponent_bid,
            )
            self.rt.behavior[winner].spent_est += opponent_bid
        self._finish_round()

    def _action_snipe(self, action: Dict[str, object]) -> None:
        if not (2 <= self.rt.round_num < self.rt.config.rounds):
            self._action_pass()
            return
        cost = int(self.rt.econ.early_bid_costs.get(self.rt.round_num, 0) or 0)
        self.rt.snipe_cost += cost
        self.rt.sunk_cost += cost
        self.rt.phase = "抢拍阶段"
        self._emit("snipe_rush", 1, cost=cost, target_bid=cost)
        self.rt.clues_won += 1
        bonus = 2 if self._slug(1) == "fioni" else 0
        if bonus:
            self.rt.behavior[1].skill_counter["snipe_bonus_clues"] = (
                self.rt.behavior[1].skill_counter.get("snipe_bonus_clues", 0) + 2
            )
        self.rt.info["self_snipe_bonus_clues"] = bonus
        self._reveal_from_offer(None, extra_full=1 + bonus)
        self._enter_final()

    def _action_final_bid(self, action: Dict[str, object]) -> None:
        if self.rt.phase not in ("最终拍卖", "出价阶段"):
            self._action_pass()
            return
        if self.rt.final_bids_left <= 0:
            self._settle()
            return
        step_values = list(self.rt.econ.positive_steps) or [250_000]
        amount = action.get("amount")
        if amount is None:
            base = max(self.rt.final_bid, self.rt.econ.final_min_bid - step_values[0])
            amount = int(base + step_values[0])
        amount = int(amount)
        if amount <= self.rt.final_bid:
            amount = self.rt.final_bid + step_values[0]
        self.rt.final_bid = amount
        self.rt.final_bids_left -= 1
        self.rt.final_leader_seat = 1
        self._emit("final_bid", 1, cost=0, target_bid=amount)
        # Step-by-step opponent counter-bidding along real positive_steps up to opp_caps
        step_choices = list(self.rt.econ.positive_steps) or [250_000]
        cur_top = max(self.rt.final_top, amount)
        contenders = [s for s in (2, 3, 4) if int(self.rt.opp_caps.get(s, 0)) > cur_top]
        if contenders:
            actor = self.rt.rng.choice(contenders)
            raise_step = int(self.rt.rng.choice(step_choices))
            new_top = amount + raise_step
            self.rt.final_top = max(self.rt.final_top, new_top)
            self.rt.final_leader_seat = actor
            self._emit("final_bid", actor, cost=0, target_bid=self.rt.final_top)
        else:
            for seat in (2, 3, 4):
                if seat != self.rt.final_leader_seat:
                    self._emit("pass", seat, cost=0)
        if self.rt.final_bids_left <= 0:
            self._settle()

    def _action_pass(self) -> None:
        if self.rt.phase in ("最终拍卖", "出价阶段"):
            self._settle()
            return
        if self.rt.phase == "线索购买":
            self.rt.phase = "线索拍卖"
            self.rt.offers = [
                offer.model_copy(
                    update={
                        "offer_type": "auction",
                        "current_bid": int(self.rt.econ.clue_buy_cost),
                        "high_bid": int(self.rt.econ.clue_buy_cost),
                    }
                )
                for offer in self._make_offers("auction")
            ]
            return
        if self.rt.phase == "线索拍卖":
            self.rt.clue_spend += 0
            self._emit("pass", 1, cost=0)
            self._finish_round()
            return
        self._finish_round()

    def _finish_round(self) -> None:
        if self.rt.round_num >= 4:
            self._enter_final()
            return
        if self._maybe_opponent_snipe():
            return
        self._enter_round(self.rt.round_num + 1)

    def _settle(self) -> None:
        if self.rt.done:
            return
        self.rt.phase = "结算"
        entry = int(self.rt.econ.entry_fee)
        self_net: int
        if self.rt.final_bid > self.rt.final_top:
            winner = 1
            winner_all_in = (
                entry + self.rt.clue_spend + self.rt.snipe_cost + self.rt.final_bid
            )
            self_net = self.rt.true_value - winner_all_in
            nets = {1: self_net}
            for seat in range(2, 5):
                row = self.rt.behavior[seat]
                nets[seat] = -(entry + row.spent_est)
        else:
            winner = 3
            for seat in (2, 3, 4):
                row = self.rt.behavior[seat]
                if (
                    row.spent_est + self.rt.final_top
                    >= self.rt.behavior[winner].spent_est + self.rt.final_top
                ):
                    winner = seat
                    break
            winner_all_in = (
                entry + self.rt.behavior[winner].spent_est + self.rt.final_top
            )
            payout = int(dividend(winner_all_in, self.rt.true_value))
            self_net = int(payout) - (entry + self.rt.clue_spend + self.rt.snipe_cost)
            nets = {1: self_net}
            for seat in range(2, 5):
                row = self.rt.behavior[seat]
                if seat == winner:
                    nets[seat] = self.rt.true_value - winner_all_in
                else:
                    nets[seat] = int(payout) - (entry + row.spent_est)
        self.rt.done = True
        self.rt.info.update(
            {
                "winner_seat": winner,
                "true_value": self.rt.true_value,
                "winner_all_in": winner_all_in,
                "nets": {str(k): int(v) for k, v in nets.items()},
                "self_net": int(self_net),
                "dividend": int(max(0, self_net)) if winner != 1 else 0,
                "sunk_cost": self.rt.sunk_cost,
                "ref_min": self.rt.ref_min,
                "ref_max": self.rt.ref_max,
            }
        )
        self._packet()

    # -------------------------------------------------------------- packets
    def _board_summary(self) -> Dict[str, object]:
        by_quality: Dict[str, int] = {}
        by_category: Dict[str, int] = {}
        known_value = 0
        for idx, item in enumerate(self.rt.items):
            if idx in self.rt.revealed_indices:
                q = QUALITY_LABELS.get(item.quality, str(item.quality))
                by_quality[q] = by_quality.get(q, 0) + 1
                c = CATEGORY_NAMES.get(item.category_id, str(item.category_id))
                by_category[c] = by_category.get(c, 0) + 1
            if idx in self.rt.full_revealed_indices:
                known_value += int(item.value)
        solid_cnt = len(self.rt.revealed_indices)
        full_cnt = len(self.rt.full_revealed_indices)
        return {
            "items_detected": len(self.rt.items),
            "solid_items": solid_cnt,
            "dashed_items": max(0, len(self.rt.items) - solid_cnt),
            "grey_big_items": max(0, solid_cnt - full_cnt),
            "full_info_items": full_cnt,
            "known_value": known_value,
            "by_quality": by_quality,
            "by_category": by_category,
            "exhausted_qualities": list(self.rt.exhausted_qualities),
            "exhausted_categories": list(self.rt.exhausted_categories),
            "total_items": len(self.rt.items),
            "total_cells": int(sum(item.occupied_cells for item in self.rt.items)),
            "sim_seed": self.rt.config.seed,
        }

    def _packet(self) -> JevStatePacket:
        seat_chars = [self._slug(seat) if seat <= 4 else None for seat in range(1, 5)]
        return JevStatePacket(
            seat_characters=seat_chars,
            venue=self.rt.config.venue,
            round_num=self.rt.round_num,
            phase=self.rt.phase,
            sunk_cost=self.rt.sunk_cost,
            ref_min=self.rt.ref_min,
            ref_max=self.rt.ref_max,
            board_summary=self._board_summary(),
            players_behavior=[
                self.rt.behavior[seat] for seat in sorted(self.rt.behavior)
            ],
            clue_offers=list(self.rt.offers),
            recent_events=list(self.rt.events[-80:]),
            parse_confidence="high",
            warnings=[],
            timestamp=float(self.rt.config.seed),
            suggested_action=self._suggestion(),
        )

    def _suggestion(self) -> str:
        if self.rt.done:
            return "本局已结算"
        if self.rt.phase == "线索购买":
            return "购买信息增益最高的线索卡"
        if self.rt.phase == "线索拍卖":
            return "仅当 Max WTP 高于当前价时跟拍"
        if self.rt.phase == "最终拍卖":
            return f"剩余出价 {self.rt.final_bids_left} 次，按步长加价或吃分红"
        return "观察阶段"

    # ------------------------------------------------------------ heuristic
    def _heuristic_action(self) -> Dict[str, object]:
        if self.rt.done:
            return {"type": "pass"}
        if self.rt.phase == "线索购买":
            best = None
            best_score = -1
            for offer in self.rt.offers:
                score = len(offer.reveal_dims or []) * 2 + int(offer.reveal_count or 0)
                if best is None or score > best_score:
                    best, best_score = offer, score
            if best is not None and self.rt.rng.random() < 0.75:
                return {"type": "buy", "card_index": best.card_index}
            return {"type": "pass"}
        if self.rt.phase == "线索拍卖":
            offer = self.rt.offers[0] if self.rt.offers else None
            price = int(offer.current_bid or 0) if offer else 0
            cap = (self.rt.ref_min + self.rt.ref_max) * 0.05
            if offer is not None and price <= cap:
                return {
                    "type": "bid_step",
                    "card_index": offer.card_index,
                    "amount": price + max(1, int(self.rt.econ.clue_buy_cost * 0.2)),
                }
            return {"type": "pass"}
        if self.rt.phase in ("最终拍卖", "出价阶段"):
            if self.rt.final_bids_left <= 0:
                return {"type": "pass"}
            mid = (self.rt.ref_min + self.rt.ref_max) / 2.0
            if self.rt.final_bid < mid * 0.60:
                steps = list(self.rt.econ.positive_steps) or [250_000]
                return {
                    "type": "final_bid",
                    "amount": max(
                        int(self.rt.econ.final_min_bid),
                        self.rt.final_bid + int(steps[0]),
                    ),
                }
            return {"type": "pass"}
        return {"type": "pass"}

    # ------------------------------------------------------- counterfactual
    def eval_counterfactual(
        self,
        snapshot: JevStatePacket,
        candidate_actions: Optional[Sequence[Dict[str, object]]] = None,
        rollouts: Optional[int] = None,
    ) -> Dict[str, object]:
        """Roll every candidate action to settlement from the snapshot.

        Returns per-action 10-bucket labels plus the best ``choice_bucket`` and
        ``noul_pos_prob`` aggregated over the rollouts.
        """
        actions = list(candidate_actions or default_candidates(snapshot))
        k = int(rollouts or self.rt.config.rollouts or 4)
        base = copy.deepcopy(self.rt)
        seed = int(snapshot.board_summary.get("sim_seed", self.rt.config.seed) or 0)
        snapshot_rt = self._fast_forward(seed, snapshot)
        results: List[Dict[str, object]] = []
        ref_min = snapshot.ref_min or int(seed * 0)
        ref_max = snapshot.ref_max or 0
        if not ref_min or not ref_max:
            econ_scale = max(1, int(self.rt.econ.recommended_capital))
            ref_min = ref_min or int(econ_scale * 0.15)
            ref_max = ref_max or int(econ_scale * 0.65)
        for idx, action in enumerate(actions):
            nets: List[int] = []
            for draw in range(k):
                self.rt = copy.deepcopy(snapshot_rt)
                self.rt.rng = random.Random(
                    base.rng.randint(0, 10**9) + idx * 131 + draw
                )
                self.step(dict(action))
                steps = 0
                while not self.rt.done and steps < 40:
                    self.step(self._heuristic_action())
                    steps += 1
                info = dict(self.rt.info)
                nets.append(int(info.get("self_net", 0) or 0))
            mean_net = sum(nets) / max(1, len(nets))
            results.append(
                {
                    "action": dict(action),
                    "mean_net": round(mean_net, 1),
                    "min_net": min(nets) if nets else 0,
                    "max_net": max(nets) if nets else 0,
                    "score_bucket": bucketize(mean_net, ref_min, ref_max),
                    "noul_pos_prob": round(
                        sum(1 for n in nets if n > 0) / max(1, len(nets)), 3
                    ),
                }
            )
        best = max(results, key=lambda row: float(row["mean_net"])) if results else None
        self.rt = base
        return {
            "ref_min": ref_min,
            "ref_max": ref_max,
            "candidates": results,
            "choice_bucket": int(best["score_bucket"]) if best else 0,
            "noul_pos_prob": float(best["noul_pos_prob"]) if best else 0.0,
            "best_action": dict(best["action"]) if best else None,
        }

    def _fast_forward(self, seed: int, snapshot: JevStatePacket) -> _Runtime:
        config = copy.deepcopy(self.rt.config if self.rt else SimConfig(seed=seed))
        config.seed = seed
        config.venue = snapshot.venue or config.venue
        self.reset(config)
        guard = 0
        while (
            not self.rt.done
            and self.rt.round_num < max(1, int(snapshot.round_num))
            and guard < 20
        ):
            self.step({"type": "pass"})
            guard += 1
        if not self.rt.done and self.rt.phase != snapshot.phase and snapshot.phase:
            self.step({"type": "pass"})
        self.rt.sunk_cost = int(snapshot.sunk_cost or self.rt.sunk_cost)
        if snapshot.players_behavior:
            self.rt.behavior = {
                row.seat: row.model_copy(deep=True) for row in snapshot.players_behavior
            }
        if snapshot.clue_offers:
            self.rt.offers = [
                offer.model_copy(deep=True) for offer in snapshot.clue_offers
            ]
        return copy.deepcopy(self.rt)


def bucketize(value: float, ref_min: int, ref_max: int) -> int:
    span = max(1.0, float(ref_max) - float(ref_min))
    position = (float(value) - float(ref_min)) / span
    return int(max(0, min(9, math.floor(position * 10.0))))


def default_candidates(packet: JevStatePacket) -> List[Dict[str, object]]:
    phase = packet.phase or ""
    if phase == "线索购买":
        cards = [o.card_index for o in packet.clue_offers if o.offer_type == "buy"] or [
            1
        ]
        return [{"type": "pass"}] + [
            {"type": "buy", "card_index": card} for card in cards[:3]
        ]
    if phase == "线索拍卖":
        cards = [
            o.card_index for o in packet.clue_offers if o.offer_type == "auction"
        ] or [1]
        return [{"type": "pass"}] + [
            {
                "type": "bid_step",
                "card_index": card,
                "amount": int(
                    next(
                        (
                            o.current_bid
                            for o in packet.clue_offers
                            if o.card_index == card
                        ),
                        0,
                    )
                    or 0
                ),
            }
            for card in cards[:3]
        ]
    if phase in ("最终拍卖", "出价阶段"):
        base = int(packet.sunk_cost or 0)
        return [
            {"type": "pass"},
            {"type": "final_bid", "amount": base + 250_000},
            {"type": "final_bid", "amount": base + 750_000},
        ]
    return [{"type": "pass"}]


def run_batch(
    num_matches: int,
    out_jsonl: Path,
    *,
    venue: str = "fuhao",
    seed: int = 7,
    rollouts: int = 4,
    priors_path: Optional[Path] = None,
    step_level: bool = False,
) -> Dict[str, object]:
    """Play ``num_matches`` heuristic matches and export one JSONL dataset."""
    loaded_profiles = load_calibrated_priors(priors_path)
    weighted_profiles = _register_priors_profiles(loaded_profiles)
    profile_ids = [w[0] for w in weighted_profiles] or list(PROFILE_FACTORS.keys())
    profile_weights = [w[1] for w in weighted_profiles] or [1.0] * len(profile_ids)

    master_rng = random.Random(int(seed))
    venues_pool = ("dazhong", "xingui", "fuhao") if venue == "all" else (venue,)
    engine = SimMatchEngine(
        config=SimConfig(venue=venues_pool[0], seed=seed, rollouts=rollouts)
    )
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    wins = 0
    total_net = 0
    with out_jsonl.open("w", encoding="utf-8") as handle:
        for match_index in range(int(num_matches)):
            match_venue = master_rng.choice(venues_pool)
            seat_chars = [master_rng.choice(ALL_CHARACTERS) for _ in range(4)]
            opp_profs = {
                seat: master_rng.choices(profile_ids, weights=profile_weights, k=1)[0]
                for seat in (2, 3, 4)
            }
            config = SimConfig(
                venue=match_venue,
                seed=int(seed) + match_index,
                seat_characters=seat_chars,
                opponent_profiles=opp_profs,
                rollouts=rollouts,
            )
            packet = engine.reset(config)
            trajectory: List[Tuple[JevStatePacket, Dict[str, object]]] = []
            steps = 0
            final_info: Dict[str, object] = {}
            while not engine.rt.done and steps < 60:
                snapshot = packet
                action = engine._heuristic_action()
                trajectory.append((snapshot, action))
                packet, done, info = engine.step(action)
                if done:
                    final_info = info
                steps += 1

            if not trajectory or not final_info:
                continue

            net = int(final_info.get("self_net", 0) or 0)
            true_val = int(final_info.get("true_value", 0) or 0)
            opp_top = int(engine.rt.final_top or 0)
            snipe_happened = any(
                ev.event_type == "snipe_rush" for ev in engine.rt.events
            )
            if int(final_info.get("winner_seat", 0) or 0) == 1:
                wins += 1
            total_net += net

            emit_list = trajectory if step_level else [trajectory[-1]]
            for step_idx, (snap, act) in enumerate(emit_list):
                rmin = snap.ref_min or 0
                rmax = snap.ref_max or 0
                score_b = bucketize(true_val, rmin, rmax)
                choice_b = bucketize(opp_top, rmin, rmax)
                noul_pos = 1.0 if net > 0 else 0.0
                labels = {
                    "score_bucket": score_b,
                    "choice_bucket": choice_b,
                    "noul_pos_prob": noul_pos,
                    "opp_snipe_prob": 1.0 if snipe_happened else 0.0,
                    "true_value": true_val,
                    "opp_final_top": opp_top,
                    "self_net": net,
                }
                row = {
                    "match_index": match_index,
                    "step_index": step_idx,
                    "seed": config.seed,
                    "snapshot": snap.model_dump(),
                    "action": act,
                    "final_info": final_info,
                    "labels": labels,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                row_count += 1
    return {
        "matches": int(num_matches),
        "rows": row_count,
        "wins": wins,
        "mean_self_net": round(total_net / max(1, int(num_matches)), 1),
        "out": str(out_jsonl),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ZZZ self-play simulator")
    parser.add_argument("--matches", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("tests/scratch_sim.jsonl"))
    parser.add_argument("--venue", default="fuhao")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--priors", type=Path, default=None)
    parser.add_argument("--step-level", action="store_true")
    args = parser.parse_args(argv)
    summary = run_batch(
        args.matches,
        args.out,
        venue=args.venue,
        seed=args.seed,
        rollouts=args.rollouts,
        priors_path=args.priors,
        step_level=args.step_level,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
