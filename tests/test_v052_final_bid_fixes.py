"""Targeted regression tests for v0.5.2 final-bid tracker fixes (5b / 5c)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from zzz_auction.models import BidRanking, FinalBidState, MatchState
from zzz_auction.vision import MatchStateTracker


def _ranking(bid: int, *, seat: str = "2P", is_self: bool = False) -> BidRanking:
    return BidRanking(
        rank=1,
        player="我" if is_self else seat,
        bid=bid,
        is_self=is_self,
        player_verified=True,
    )


def _panel_state(bid: int, **kwargs) -> FinalBidState:
    row = _ranking(bid, **kwargs)
    return FinalBidState(
        rankings=[row],
        rank_bid_values=[bid],
        my_bid=bid if row.is_self else None,
    )


class FakeFinalParser:
    """Minimal parser double for exercising ``MatchStateTracker.update_final``."""

    def __init__(self) -> None:
        self.sunk_values = []

    def _looks_like_final_panel(self, frame) -> bool:
        return True

    def detect_screen_and_header(self, *args, **kwargs):
        return ("board", 5, "最终拍卖", None, None)

    def parse_countdown(self, frame):
        return None

    def parse_final_bid_state(self, *args, **kwargs):
        return None

    def parse_sunk_cost(self, frame):
        return self.sunk_values.pop(0)

    def parse_seat_ready(self, frame):
        return []

    def parse_balance(self, frame):
        return None

    def parse_p1_trait_badge(self, frame):
        return None

    def parse_snipe_seat(self, *args, **kwargs):
        return None

    def reset_parser_caches(self) -> None:
        pass


class UpdateFinalSunkCostTests(unittest.TestCase):
    def test_update_final_increases_sunk_cost_monotonically_without_freeze(
        self,
    ) -> None:
        parser = FakeFinalParser()
        parser.sunk_values = [150_000, 80_000, 200_000]
        tracker = MatchStateTracker(parser)  # type: ignore[arg-type]
        tracker.state = MatchState(
            screen_type="board",
            round_num=5,
            phase="最终拍卖",
            venue="fuhao",
            sunk_cost=100_000,
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        state = tracker.update_final(frame)
        self.assertIsNotNone(state)
        assert state is not None
        self.assertEqual(state.sunk_cost, 150_000)

        tracker.update_final(frame)
        self.assertEqual(tracker.state.sunk_cost, 150_000)

        tracker.update_final(frame)
        self.assertEqual(tracker.state.sunk_cost, 200_000)


class FinalBidStabilizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = MatchStateTracker(SimpleNamespace())  # type: ignore[arg-type]
        self.tracker.state.venue = "dazhong"  # cap 300k -> upper bound 900k; step 50k

    def test_valid_step_increase_accepts_immediately(self) -> None:
        first = self.tracker._stabilize_final_bid_state(_panel_state(600_000))
        self.assertEqual(first.rankings[0].bid, 600_000)

        second = self.tracker._stabilize_final_bid_state(_panel_state(650_000))
        self.assertEqual(second.rankings[0].bid, 650_000)
        self.assertEqual(second.rank_bid_values, [650_000])

    def test_over_cap_and_bad_step_require_two_consistent_frames(self) -> None:
        # Out-of-bounds jump (> 3x cap): retain previous value on first frame.
        self.tracker._stabilize_final_bid_state(_panel_state(600_000))
        bad_high = self.tracker._stabilize_final_bid_state(_panel_state(1_000_000))
        self.assertEqual(bad_high.rankings[0].bid, 600_000)
        self.assertEqual(bad_high.rank_bid_values, [600_000])
        accepted_high = self.tracker._stabilize_final_bid_state(_panel_state(1_000_000))
        self.assertEqual(accepted_high.rankings[0].bid, 1_000_000)

        # Invalid step multiple (delta 20k, step 50k) also debounces once.
        self.tracker.begin_new_match()
        self.tracker._stabilize_final_bid_state(_panel_state(600_000))
        bad_step = self.tracker._stabilize_final_bid_state(_panel_state(620_000))
        self.assertEqual(bad_step.rankings[0].bid, 600_000)
        accepted_step = self.tracker._stabilize_final_bid_state(_panel_state(620_000))
        self.assertEqual(accepted_step.rankings[0].bid, 620_000)

    def test_regression_requires_two_frames_and_self_bid_syncs(self) -> None:
        self.tracker._stabilize_final_bid_state(_panel_state(600_000, is_self=True))
        regressed = self.tracker._stabilize_final_bid_state(
            _panel_state(400_000, is_self=True)
        )
        self.assertEqual(regressed.rankings[0].bid, 600_000)
        self.assertEqual(regressed.my_bid, 600_000)
        self.assertEqual(regressed.rank_bid_values, [600_000])

        confirmed = self.tracker._stabilize_final_bid_state(
            _panel_state(400_000, is_self=True)
        )
        self.assertEqual(confirmed.rankings[0].bid, 400_000)
        self.assertEqual(confirmed.my_bid, 400_000)

    def test_reset_and_new_match_clear_debounce_history(self) -> None:
        parser = FakeFinalParser()
        tracker = MatchStateTracker(parser)  # type: ignore[arg-type]
        tracker.state.venue = "dazhong"
        tracker._stabilize_final_bid_state(_panel_state(600_000))

        # Without reset, 400k would be treated as a regression and held back.
        tracker._stabilize_final_bid_state(_panel_state(1_000_000))
        tracker.reset()
        tracker.state.venue = "dazhong"
        fresh = tracker._stabilize_final_bid_state(_panel_state(400_000))
        self.assertEqual(fresh.rankings[0].bid, 400_000)

        tracker._stabilize_final_bid_state(_panel_state(600_000))
        tracker.begin_new_match()
        fresh_round = tracker._stabilize_final_bid_state(_panel_state(400_000))
        self.assertEqual(fresh_round.rankings[0].bid, 400_000)


if __name__ == "__main__":
    unittest.main()
