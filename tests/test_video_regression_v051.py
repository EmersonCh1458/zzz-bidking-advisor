"""Regression tests from the 2026-12-13 1P playtest recording.

The keyframes live in ``tests/video_keyframes`` (extracted from
``playtest/测试视频/2026-12-13 20-16-57_gemini.mp4``) so the exact 1P pixel
layout stays covered without shipping the 21-minute recording.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from zzz_auction.models import DebriefGroundTruth, MatchState, PlayerSlot
from zzz_auction.server import AppEngine
from zzz_auction.vision import BoardVisionParser

KEYFRAME_DIR = Path(__file__).resolve().parent / "video_keyframes"


def _frame(name: str) -> np.ndarray:
    path = KEYFRAME_DIR / name
    if not path.exists():
        raise unittest.SkipTest(f"missing video keyframe: {path}")
    frame = cv2.imread(str(path))
    if frame is None:
        raise unittest.SkipTest(f"unreadable video keyframe: {path}")
    return frame


class RecordingFrameTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = BoardVisionParser()

    def _offer(self, frame: np.ndarray, card_index: int):
        offers = self.parser.parse_round_offers(frame)
        return next((offer for offer in offers if offer.card_index == card_index), None)

    def test_third_match_r1_card3_is_4p_15600(self) -> None:
        offer = self._offer(_frame("match3_r1_card3_15600.png"), 3)
        self.assertIsNotNone(offer)
        assert offer is not None
        self.assertEqual(offer.current_bid, 15_600)
        self.assertEqual(offer.current_bidder_seat, 4)
        self.assertEqual(offer.next_bid, 18_200)
        self.assertEqual(offer.prev_bidder_seats, [3])
        self.assertNotIn("15,600", offer.text)
        self.assertFalse(offer.purchased)

    def test_fourth_match_r1_card2_is_3p_20000(self) -> None:
        offer = self._offer(_frame("match4_r1_card2_20000.png"), 2)
        self.assertIsNotNone(offer)
        assert offer is not None
        self.assertEqual(offer.current_bid, 20_000)
        self.assertEqual(offer.current_bidder_seat, 3)
        self.assertEqual(offer.next_bid, 24_000)
        self.assertEqual(offer.prev_bidder_seats, [4])
        self.assertNotIn("20,000", offer.text)
        self.assertFalse(offer.purchased)

    def test_final_rank_seats_are_not_faked_as_1p(self) -> None:
        frame = _frame("final_ranks.png")
        state = self.parser.parse_final_bid_state(
            frame, phase="出价阶段", venue="xingui"
        )
        self.assertIsNotNone(state)
        assert state is not None
        seats = [
            int(row.player[0])
            for row in state.rankings
            if row.player and row.player[0] in "1234"
        ]
        self.assertEqual(len(seats), 4)
        self.assertEqual(len(set(seats)), 4)
        self.assertLessEqual(sum(1 for row in state.rankings if row.is_self), 1)
        bids = {int(row.player[0]): int(row.bid) for row in state.rankings}
        self.assertEqual(bids[1], 0)
        self.assertEqual(bids[2], 6_600_000)
        self.assertEqual(bids[3], 7_100_000)
        self.assertEqual(bids[4], 0)
        self.assertTrue(
            next(row for row in state.rankings if row.player == "1P").is_self
        )
        self.assertEqual(self.parser.parse_balance(frame), 6_900_283)

    def test_seat_ready_and_balance_header(self) -> None:
        frame = _frame("seat_ready.png")
        self.assertEqual(
            self.parser.parse_seat_ready(frame), [False, False, True, False]
        )

    def test_crown_seat_is_stable_across_two_frames(self) -> None:
        frame = _frame("snipe_crown.png")
        first = self.parser.parse_snipe_seat(frame, 5, "出价阶段")
        second = self.parser.parse_snipe_seat(frame, 5, "出价阶段")
        self.assertEqual(first, 4)
        self.assertEqual(first, second)

    def test_early_bid_cost_and_trait_badge_keyframes(self) -> None:
        self.assertEqual(
            self.parser.parse_early_bid_cost(_frame("seat_ready.png")), 150_000
        )
        self.assertEqual(
            self.parser.parse_early_bid_cost(_frame("match3_r1_card3_15600.png")), 0
        )
        self.assertIsNone(self.parser.parse_early_bid_cost(_frame("final_ranks.png")))
        self.assertEqual(self.parser.parse_p1_trait_badge(_frame("seat_ready.png")), "")


class SettlementConfigTests(unittest.TestCase):
    def _engine(self) -> AppEngine:
        engine = AppEngine.__new__(AppEngine)
        engine._run_id = "run-video-regression"
        engine._init_tracking_state()
        engine._compute_lock = threading.Lock()
        engine._snapshot_lock = threading.Lock()
        engine._state_snapshot = {}
        engine._pred_snapshot = None
        engine._advice_snapshot = {}
        engine.last_prediction = None
        engine._build_advice = lambda state, pred, fast_final=False: {}
        return engine

    @staticmethod
    def _debrief() -> MatchState:
        return MatchState(
            screen_type="debrief",
            round_num=5,
            phase="结算",
            venue="xingui",
            players=[PlayerSlot(seat=1, character_slug="wanzhou", is_self=True)],
            debrief=DebriefGroundTruth(
                outcome="won",
                winner_name="EmilaCiallo",
                box_value=2_544_900,
                winner_cost=1_308_600,
                winner_profit=1_236_300,
                player_pnls={
                    "1P": 1_236_300,
                    "2P": -50_000,
                    "3P": -50_000,
                    "4P": -211_200,
                },
                is_complete=True,
            ),
        )

    def test_save_settlements_config_writes_default_path(self) -> None:
        engine = self._engine()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settlements.jsonl"
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch(
                    "zzz_auction.server.load_config",
                    return_value={"save_settlements": True},
                ),
                mock.patch(
                    "zzz_auction.server.default_settlement_path",
                    return_value=path,
                ),
            ):
                os.environ.pop("ZZZ_SETTLEMENT_LOG", None)
                engine._publish_snapshot(self._debrief(), None, {})
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["ground_truth"]["box_value"], 2_544_900)
        self.assertEqual(rows[0]["ground_truth"]["winner_profit"], 1_236_300)

    def test_incomplete_debrief_with_pnl_writes_even_when_board(self) -> None:
        engine = self._engine()
        engine._match_id = "match_latched_test"
        debrief = self._debrief()
        latched = debrief.model_copy(
            update={
                "screen_type": "board",
                "debrief": debrief.debrief.model_copy(update={"is_complete": False})
                if debrief.debrief
                else None,
            }
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settlements.jsonl"
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch(
                    "zzz_auction.server.load_config",
                    return_value={"save_settlements": True},
                ),
                mock.patch(
                    "zzz_auction.server.default_settlement_path",
                    return_value=path,
                ),
            ):
                os.environ.pop("ZZZ_SETTLEMENT_LOG", None)
                # The HUD already shows these PnLs, so they must hit disk even
                # while the quality grid keeps is_complete=False.
                engine._publish_snapshot(latched, None, {})
                self.assertTrue(path.exists())
                engine._publish_snapshot(
                    MatchState(screen_type="board", round_num=5), None, {}
                )
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["ground_truth"]["is_complete"])
        self.assertEqual(rows[0]["ground_truth"]["player_pnls"]["1P"], 1_236_300)


if __name__ == "__main__":
    unittest.main()
