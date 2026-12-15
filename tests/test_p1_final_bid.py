"""P1 Step 1: the final-auction plan must respect the live ranking.

Evidence: playtest run 2026-12-08 13:08 (fuhao).  2P led with 4,100,000 while
the HUD kept advising "加价至 1,500,000" - a price that could never win - and
never told the player that abandoning would pay the 25% dividend instead.
"""

import unittest
from unittest import mock

import numpy as np

from zzz_auction.advisor import advise_final_bid
from zzz_auction.models import (
    BidRanking,
    FinalBidState,
    MatchState,
    PredictionResult,
)
from zzz_auction.policy import (
    MAX_STEP_PRESSES,
    _press_path,
    load_venue_economics,
    plan_final_bid,
)
from zzz_auction.vision import BoardVisionParser, parse_final_bid_texts


def make_prediction(total: float = 2_000_000) -> PredictionResult:
    return PredictionResult(
        expected_total=total,
        median_total=total,
        p10=total * 0.6,
        p25=total * 0.75,
        p75=total * 1.2,
        p90=total * 1.4,
        known_expected=total * 0.6,
        known_min=int(total * 0.2),
        known_max=int(total * 0.6),
        unknown_expected=total * 0.4,
        estimated_total_cells=110,
        revealed_cells=10,
        unknown_cells=100,
        recommended_bid_safe=500_000,
        recommended_bid_fair=750_000,
        simulations=200,
        effective_sample_size=180,
    )


def row(rank, player, bid, is_self=False, verified=True):
    return BidRanking(
        rank=rank,
        player=player,
        bid=bid,
        is_self=is_self,
        player_verified=verified,
    )


def make_state(venue="fuhao", rankings=(), my_bid=600_000, remaining=4, **kwargs):
    rankings = list(rankings)
    kwargs.setdefault("min_bid", 600_000)
    return MatchState(
        venue=venue,
        sunk_cost=39_000,
        final_bid_state=FinalBidState(
            rankings=rankings,
            rank_bid_values=[item.bid for item in rankings],
            my_bid=my_bid,
            remaining_bids=remaining,
            max_bids=5,
            **kwargs,
        ),
    )


class LeaderAwareTargetTests(unittest.TestCase):
    """A raise target has to beat the table, not just the starting price."""

    def setUp(self):
        self.econ = load_venue_economics("fuhao")

    def test_chases_the_leader_with_the_cheapest_dialable_price(self):
        state = make_state(
            rankings=[
                row(1, "2P", 1_100_000),
                row(2, "我", 600_000, is_self=True),
            ],
        )
        plan = plan_final_bid(make_prediction(6_000_000), state, self.econ)
        self.assertEqual(plan.action, "raise")
        # 1,100,000 + one 500,000 step: the cheapest price that takes the lead.
        self.assertEqual(plan.target_bid, 1_600_000)
        self.assertGreater(plan.target_bid, 1_100_000)
        self.assertEqual(plan.press_path, (500_000, 500_000))
        self.assertLessEqual(len(plan.press_path), MAX_STEP_PRESSES)
        self.assertIn("1,100,000", plan.instruction)

    def test_replayed_1308_board_abandons_instead_of_raising_into_the_leader(self):
        state = make_state(
            rankings=[
                row(1, "2P", 4_100_000),
                row(2, "4P", 3_600_000),
                row(3, "3P", 3_100_000),
                row(4, "我", 600_000, is_self=True),
            ],
        )
        # The 13:08 board: E[V]=3,257,258, P90=4,560,161.
        plan = plan_final_bid(make_prediction(3_257_258), state, self.econ)
        self.assertEqual(plan.action, "abandon")
        self.assertEqual(plan.target_bid, 600_000)
        self.assertEqual(plan.increment, 0)
        self.assertEqual(plan.press_path, ())
        self.assertIn("4,100,000", plan.reason)
        self.assertIn("4,600,000", plan.reason)
        self.assertGreater(plan.expected_dividend, 0)

    def test_leading_player_is_never_told_to_raise(self):
        state = make_state(
            rankings=[
                row(1, "我", 4_100_000, is_self=True),
                row(2, "2P", 3_600_000),
            ],
            my_bid=4_100_000,
            is_leading=True,
        )
        plan = plan_final_bid(make_prediction(3_257_258), state, self.econ)
        self.assertEqual(plan.action, "hold")
        self.assertEqual(plan.target_bid, 4_100_000)
        self.assertEqual(plan.increment, 0)
        self.assertEqual(plan.press_path, ())
        self.assertEqual(plan.expected_dividend, 0.0)
        self.assertIn("保持领先", plan.instruction)

    def test_must_raise_overrides_a_tied_lead(self):
        state = make_state(
            rankings=[
                row(1, "我", 1_600_000, is_self=True),
                row(2, "2P", 1_600_000),
            ],
            my_bid=1_600_000,
            is_leading=True,
            must_raise=True,
        )
        plan = plan_final_bid(make_prediction(6_000_000), state, self.econ)
        self.assertEqual(plan.action, "raise")
        self.assertEqual(plan.target_bid, 2_100_000)

    def test_far_leader_beyond_the_buttons_is_abandoned(self):
        state = make_state(
            rankings=[
                row(1, "2P", 20_000_000),
                row(2, "我", 600_000, is_self=True),
            ],
        )
        plan = plan_final_bid(make_prediction(40_000_000), state, self.econ)
        self.assertEqual(plan.action, "abandon")
        self.assertEqual(plan.press_path, ())
        self.assertIn("20,500,000", plan.reason)

    def test_unread_ranking_keeps_the_previous_behaviour(self):
        state = make_state()
        plan = plan_final_bid(make_prediction(2_000_000), state, self.econ)
        self.assertEqual(plan.action, "raise")
        self.assertEqual(plan.target_bid, 1_600_000)
        self.assertEqual(plan.press_path, (500_000, 500_000))

    def test_xingui_target_also_clears_the_leader(self):
        econ = load_venue_economics("xingui")
        state = make_state(
            venue="xingui",
            rankings=[
                row(1, "3P", 900_000),
                row(2, "我", 250_000, is_self=True),
            ],
            my_bid=250_000,
            min_bid=250_000,
        )
        plan = plan_final_bid(make_prediction(4_000_000), state, econ)
        self.assertEqual(plan.action, "raise")
        self.assertGreater(plan.target_bid, 900_000)
        self.assertIsNotNone(_press_path(250_000, plan.target_bid, econ.bid_steps))
        self.assertLessEqual(len(plan.press_path), MAX_STEP_PRESSES)

    def test_advise_final_bid_exposes_the_ranking(self):
        state = make_state(
            rankings=[
                row(1, "2P", 4_100_000),
                row(2, "我", 600_000, is_self=True),
            ],
        )
        advice = advise_final_bid(
            state, make_prediction(6_000_000), economics=self.econ
        )
        self.assertEqual(advice["leader_bid"], 4_100_000)
        self.assertEqual(advice["my_rank"], 2)
        self.assertFalse(advice["is_leading"])
        self.assertIsNone(advice["must_raise"])


class FinalPanelRankingTests(unittest.TestCase):
    """Seat badges and the confirm button must not be faked from the rank."""

    def test_unread_badge_keeps_the_player_empty(self):
        state = parse_final_bid_texts(
            rank_texts=["1st", "2nd", "3rd", "4th"],
            bid_texts=[4_100_000, 3_600_000, 3_100_000, 600_000],
            my_bid_text="600,000",
            remaining_text="可出价次数：4",
            min_bid_text="最低出价 600,000",
            step_options=[-500_000, 500_000, 2_000_000],
            timer_text="13",
        )
        self.assertEqual(
            state.rank_bid_values, [4_100_000, 3_600_000, 3_100_000, 600_000]
        )
        # No seat badge was read, so no row may claim a seat - not even "1P".
        self.assertTrue(all(item.player == "" for item in state.rankings))
        self.assertTrue(all(not item.player_verified for item in state.rankings))
        self.assertFalse(state.is_leading)
        self.assertEqual(state.my_bid, 600_000)
        self.assertEqual(state.remaining_bids, 4)
        self.assertEqual(state.step_options, [-500_000, 500_000, 2_000_000])

    def _parse(self, my_bid, confirm, steps):
        parser = BoardVisionParser()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        bids = ["4,100,000", "3,600,000", "3,100,000", "600,000"]

        def fake_nodet(_frame, box):
            x0, y0, _x1, _y1 = box
            if 1000 <= x0 <= 1140 and 160 <= y0 < 425:
                index = int(round((y0 - 175) / 65))
                return bids[index] if 0 <= index < 4 else "0"
            if x0 == 1140:
                return ""  # seat badges unreadable
            if x0 == 840 and y0 == 450:
                return my_bid
            if x0 == 895:
                return "可出价次数：4"
            if x0 == 790:
                return "最低出价"
            if y0 == 490 and x0 in (780, 920, 1060):
                return steps[min(2, max(0, (x0 - 780) // 140))]
            if x0 == 990:
                return confirm
            return ""

        with (
            mock.patch.object(parser, "_ocr_roi", return_value=[]),
            mock.patch.object(parser, "_ocr_text_nodet", side_effect=fake_nodet),
            mock.patch.object(parser, "_ocr_text", return_value=""),
        ):
            return parser.parse_final_bid_state(
                frame, phase="出价阶段", venue="fuhao", timer_text="13"
            )

    def test_confirm_button_forces_not_leading(self):
        state = self._parse(
            "4,100,000", "请提高出价", ["-500,000", "+500,000", "+2,000,000"]
        )
        self.assertIsNotNone(state)
        self.assertTrue(state.must_raise)
        # No badge can be read: an equal amount must NOT fabricate a 1P row.
        self.assertFalse(state.rankings[0].is_self)
        self.assertFalse(state.is_leading)
        # The other rows have no readable badge, so they stay unnamed.
        self.assertEqual(state.rankings[1].player, "")
        self.assertFalse(state.rankings[1].player_verified)
        self.assertEqual(state.step_options, [-500_000, 500_000, 2_000_000])

    def test_unsigned_step_ocr_is_dropped(self):
        state = self._parse("600,000", "", ["500,000", "500,000", "2,000,000"])
        self.assertIsNotNone(state)
        self.assertIsNone(state.must_raise)
        self.assertEqual(state.step_options, [])
        self.assertFalse(state.is_leading)


class LowFloorGuardTests(unittest.TestCase):
    """P0: <5% known-floor ratio + >3x S2 overestimate must hard-stop chasing."""

    def setUp(self):
        self.econ = load_venue_economics("fuhao")

    def _state(self):
        return make_state(
            rankings=[
                row(1, "2P", 1_000_000),
                row(2, "我", 600_000, is_self=True),
            ],
            my_bid=600_000,
        )

    def test_low_known_floor_and_extreme_overestimate_forces_abandon(self):
        prediction = make_prediction(4_000_000).model_copy(
            update={"known_min": 100_000}
        )
        plan = plan_final_bid(prediction, self._state(), self.econ)
        self.assertEqual(plan.action, "abandon")
        self.assertEqual(plan.target_bid, 600_000)
        self.assertEqual(plan.increment, 0)
        self.assertIn("风控硬护栏", plan.reason)
        self.assertIn("禁止盲目跟拍", plan.reason)
        self.assertIn("风控警示", plan.instruction)
        self.assertGreaterEqual(plan.expected_dividend, 0.0)

    def test_exact_five_percent_ratio_is_not_guarded(self):
        prediction = make_prediction(4_000_000).model_copy(
            update={"known_min": 200_000}
        )
        plan = plan_final_bid(prediction, self._state(), self.econ)
        self.assertNotIn("风控硬护栏", plan.reason)
        self.assertEqual(plan.action, "raise")

    def test_guard_requires_ev_over_three_times_anchor(self):
        prediction = make_prediction(2_500_000).model_copy(update={"known_min": 10_000})
        plan = plan_final_bid(prediction, self._state(), self.econ)
        self.assertNotIn("风控硬护栏", plan.reason)
        self.assertEqual(plan.action, "raise")


if __name__ == "__main__":
    unittest.main()
