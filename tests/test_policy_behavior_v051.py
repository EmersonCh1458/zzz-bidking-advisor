from __future__ import annotations

import unittest

from zzz_auction.behavior import BehaviorAccountant
from zzz_auction.models import (
    BidRanking,
    BoardItem,
    ClueOffer,
    FinalBidState,
    MatchState,
    PlayerSlot,
    PredictionResult,
    StatRow,
)
from zzz_auction.policy import (
    STYLE_DIVIDEND,
    infer_dynamic_opponent_posteriors,
    load_venue_economics,
    plan_final_bid,
    should_snipe,
)


def _pred(total: float = 2_000_000.0) -> PredictionResult:
    return PredictionResult(
        expected_total=total,
        median_total=total,
        p10=total * 0.6,
        p25=total * 0.8,
        p75=total * 1.2,
        p90=total * 1.4,
        known_expected=total * 0.4,
        known_min=int(total * 0.2),
        known_max=int(total * 0.5),
        unknown_expected=total * 0.6,
        estimated_total_cells=108,
        revealed_cells=10,
        unknown_cells=98,
        recommended_bid_safe=int(total * 0.7),
        recommended_bid_fair=int(total * 0.85),
        simulations=200,
        effective_sample_size=180,
    )


class BehaviorParityTests(unittest.TestCase):
    def test_auction_phase_exit_settles_opponent_spend_and_implicit_pass(self) -> None:
        acc = BehaviorAccountant()
        chars = ["miyabi", "kafka", "pelios", "fioni"]
        offers = [
            ClueOffer(
                card_index=1,
                offer_type="auction",
                price=2600,
                current_bid=5200,
                high_bid=5200,
                current_bidder_seat=4,
            ),
            ClueOffer(
                card_index=2,
                offer_type="auction",
                price=2600,
                current_bid=2600,
                high_bid=2600,
                current_bidder_seat=1,
            ),
            ClueOffer(
                card_index=3,
                offer_type="auction",
                price=1800,
                current_bid=1800,
                high_bid=1800,
                current_bidder_seat=None,
            ),
        ]
        acc.observe(
            round_num=1,
            phase="线索拍卖",
            offers=offers,
            sunk_cost=3000,
            seat_characters=chars,
        )
        # Transition to R2 buy settles card 1 for seat 4 and emits implicit pass for seats 2 & 3.
        acc.observe(
            round_num=2,
            phase="线索购买",
            offers=[],
            sunk_cost=5600,
            seat_characters=chars,
        )
        by_seat = {r.seat: r for r in acc.behavior_rows()}
        self.assertEqual(by_seat[4].spent_est, 5200)
        self.assertEqual(by_seat[4].clues_won, 1)
        self.assertEqual(by_seat[2].spent_est, 0)
        self.assertEqual(by_seat[3].spent_est, 0)

        pass_seats = {e.seat for e in acc.events if e.event_type == "pass"}
        self.assertEqual(pass_seats, {2, 3})

        state = MatchState(
            round_num=4,
            phase="最终拍卖",
            players=[
                PlayerSlot(seat=i + 1, character_slug=s, is_self=(i == 0))
                for i, s in enumerate(chars)
            ],
            behavior=acc.behavior_rows(),
            events=list(acc.events),
        )
        posts = infer_dynamic_opponent_posteriors(state)
        self.assertEqual(max(posts[3], key=posts[3].get), STYLE_DIVIDEND)

    def test_purchased_auction_card_not_double_counted(self) -> None:
        acc = BehaviorAccountant()
        chars = ["miyabi", "kafka", "pelios", "fioni"]
        acc.observe(
            round_num=1,
            phase="线索拍卖",
            offers=[
                ClueOffer(
                    card_index=1,
                    offer_type="auction",
                    price=2600,
                    current_bid=5200,
                    high_bid=5200,
                    current_bidder_seat=4,
                    purchased=True,
                )
            ],
            sunk_cost=0,
            seat_characters=chars,
        )
        acc.observe(
            round_num=2,
            phase="线索购买",
            offers=[],
            sunk_cost=0,
            seat_characters=chars,
        )
        by_seat = {r.seat: r for r in acc.behavior_rows()}
        self.assertEqual(by_seat[4].spent_est, 5200)

    def test_snipe_seat_and_final_bid_state_tracked(self) -> None:
        acc = BehaviorAccountant()
        chars = ["wanzhou", "kafka", "nangongyu", "yeshunguang"]
        acc.observe(
            round_num=2,
            phase="线索购买",
            offers=[],
            sunk_cost=3000,
            seat_characters=chars,
            snipe_seat=4,
            venue="xingui",
        )
        # Duplicate frame in 抢拍阶段 must not double-record snipe
        acc.observe(
            round_num=2,
            phase="抢拍阶段",
            offers=[],
            sunk_cost=3000,
            seat_characters=chars,
            snipe_seat=4,
            venue="xingui",
        )
        by_seat = {r.seat: r for r in acc.behavior_rows()}
        self.assertEqual(by_seat[4].sniped_rounds, [2])
        self.assertEqual(by_seat[4].spent_est, 150_000)

        final_state = FinalBidState(
            rankings=[
                BidRanking(rank=1, player="2P", bid=1_250_000, player_verified=True),
                BidRanking(rank=2, player="3P", bid=750_000, player_verified=True),
                BidRanking(
                    rank=3, player="我", bid=500_000, is_self=True, player_verified=True
                ),
            ],
            my_bid=500_000,
        )
        acc.observe(
            round_num=5,
            phase="最终拍卖",
            offers=[],
            sunk_cost=3000,
            seat_characters=chars,
            final_bid_state=final_state,
            venue="xingui",
        )
        final_events = [
            e for e in acc.events if e.event_type == "final_bid" and not e.is_self
        ]
        self.assertEqual(
            {e.seat: e.target_bid for e in final_events}, {2: 1_250_000, 3: 750_000}
        )
        self_events = [
            e for e in acc.events if e.event_type == "final_bid" and e.is_self
        ]
        self.assertEqual({e.seat: e.target_bid for e in self_events}, {1: 500_000})

    def test_final_bid_same_frame_sunk_delta_and_panel_emit_single_event(self) -> None:
        acc = BehaviorAccountant()
        chars = ["wanzhou", "kafka", "nangongyu", "yeshunguang"]
        final_state = FinalBidState(
            rankings=[
                BidRanking(
                    rank=1,
                    player="我",
                    bid=600_000,
                    is_self=True,
                    player_verified=True,
                )
            ],
            rank_bid_values=[600_000],
            my_bid=600_000,
        )
        acc.observe(
            round_num=5,
            phase="最终拍卖",
            offers=[],
            sunk_cost=600_000,
            seat_characters=chars,
            final_bid_state=final_state,
        )
        self_events = [
            e for e in acc.events if e.event_type == "final_bid" and e.seat == 1
        ]
        self.assertEqual(len(self_events), 1)
        self.assertEqual(self_events[0].target_bid, 600_000)

    def test_snipe_crown_is_recorded_only_once_per_match(self) -> None:
        acc = BehaviorAccountant()
        chars = ["wanzhou", "kafka", "nangongyu", "yeshunguang"]
        acc.observe(
            round_num=2,
            phase="线索购买",
            offers=[],
            sunk_cost=0,
            seat_characters=chars,
            snipe_seat=4,
            venue="xingui",
        )
        # A cross-round re-read (different seat/round) must not double-book the
        # globally unique 👑 snipe.
        acc.observe(
            round_num=3,
            phase="抢拍阶段",
            offers=[],
            sunk_cost=0,
            seat_characters=chars,
            snipe_seat=2,
            venue="xingui",
        )
        acc.observe(
            round_num=5,
            phase="最终拍卖",
            offers=[],
            sunk_cost=0,
            seat_characters=chars,
            snipe_seat=4,
            venue="xingui",
        )
        events = [e for e in acc.events if e.event_type == "snipe_rush"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].seat, 4)
        self.assertEqual(events[0].round_num, 2)
        by_seat = {r.seat: r for r in acc.behavior_rows()}
        self.assertEqual(by_seat[4].sniped_rounds, [2])
        self.assertEqual(by_seat[2].sniped_rounds, [])


class PolicyZeroBidDividendTests(unittest.TestCase):
    def test_zero_my_bid_has_zero_abandon_dividend(self) -> None:
        econ = load_venue_economics("fuhao")
        state = MatchState(
            venue="fuhao",
            sunk_cost=50_000,
            final_bid_state=FinalBidState(
                rankings=[
                    BidRanking(rank=1, player="2P", bid=1_100_000, player_verified=True)
                ],
                my_bid=0,
                min_bid=600_000,
                remaining_bids=5,
            ),
        )
        # E[V]=2,200,000, min_to_lead=1,600,000 -> incremental EV=+600,000 > div=0 -> raise!
        plan = plan_final_bid(_pred(2_200_000), state, econ)
        self.assertEqual(plan.expected_dividend, 0.0)
        self.assertEqual(plan.action, "raise")

    def test_zero_my_bid_above_ceiling_reports_zero_dividend(self) -> None:
        econ = load_venue_economics("fuhao")
        state = MatchState(
            venue="fuhao",
            sunk_cost=50_000,
            final_bid_state=FinalBidState(
                rankings=[
                    BidRanking(rank=1, player="2P", bid=4_100_000, player_verified=True)
                ],
                my_bid=0,
                min_bid=600_000,
                remaining_bids=5,
            ),
        )
        plan = plan_final_bid(_pred(2_200_000), state, econ)
        self.assertEqual(plan.action, "abandon")
        self.assertEqual(plan.expected_dividend, 0.0)
        self.assertIn("未出价", plan.reason)

    def test_to_jev_packet_exposes_detected_cells_and_by_cell_size_counts(self) -> None:
        state = MatchState(
            venue="fuhao",
            board_items=[
                BoardItem(r0=0, c0=0, r1=1, c1=1, has_outline=True),
                BoardItem(r0=2, c0=2, r1=2, c1=2, has_outline=False, quality=4),
            ],
            clues={"by_cell_size": {4: StatRow(count=1)}},
        )
        bs = state.to_jev_packet().board_summary
        self.assertEqual(bs["total_cells"], 5)
        self.assertEqual(bs["detected_cells"], 5)
        self.assertEqual(bs["by_cell_size_counts"], {"4": 1, "1": 1})
        self.assertIsInstance(bs["by_cell_size"][4], dict)


class LowFloorGuardV052Tests(unittest.TestCase):
    def _pred(self, total: float, known_min: int) -> PredictionResult:
        return _pred(total).model_copy(update={"known_min": known_min})

    def test_zero_known_min_does_not_trigger_low_floor_guard(self) -> None:
        econ = load_venue_economics("fuhao")
        state = MatchState(
            venue="fuhao",
            sunk_cost=0,
            final_bid_state=FinalBidState(
                rankings=[
                    BidRanking(rank=1, player="2P", bid=600_000, player_verified=True)
                ],
                my_bid=0,
                min_bid=600_000,
                remaining_bids=5,
            ),
        )
        plan = plan_final_bid(self._pred(2_000_000, 0), state, econ)
        self.assertNotIn("风控硬护栏触发", plan.reason)
        self.assertEqual(plan.action, "raise")

    def test_low_known_min_with_high_ev_triggers_guard_and_abandons(self) -> None:
        econ = load_venue_economics("fuhao")
        state = MatchState(
            venue="fuhao",
            sunk_cost=0,
            final_bid_state=FinalBidState(
                rankings=[
                    BidRanking(rank=1, player="2P", bid=600_000, player_verified=True)
                ],
                my_bid=0,
                min_bid=600_000,
                remaining_bids=5,
            ),
        )
        plan = plan_final_bid(self._pred(2_500_000, 50_000), state, econ)
        self.assertEqual(plan.action, "abandon")
        self.assertIn("风控硬护栏触发", plan.reason)
        self.assertIn("风控警示", plan.instruction)
        self.assertEqual(plan.increment, 0)


class SnipeObservedCostTests(unittest.TestCase):
    def test_zero_observed_cost_wins_over_economics_table(self) -> None:
        econ = load_venue_economics("fuhao")
        baseline = should_snipe(4, econ, 120_000, "very_high")
        self.assertFalse(baseline.should_snipe)
        observed = should_snipe(4, econ, 120_000, "very_high", observed_cost=0)
        self.assertTrue(observed.should_snipe)
        self.assertEqual(observed.cost, 0)
        self.assertAlmostEqual(
            observed.expected_value, observed.success_probability * 120_000
        )

    def test_negative_observed_cost_falls_back_to_table(self) -> None:
        econ = load_venue_economics("fuhao")
        fallback = should_snipe(2, econ, 2_000_000, "very_high", observed_cost=-1)
        baseline = should_snipe(2, econ, 2_000_000, "very_high")
        self.assertEqual(fallback.cost, baseline.cost)
        self.assertEqual(fallback.expected_value, baseline.expected_value)


if __name__ == "__main__":
    unittest.main()
