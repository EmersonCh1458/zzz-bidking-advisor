from __future__ import annotations

import time
import unittest
from pathlib import Path

import numpy as np

from zzz_auction.catalog import CollectibleCatalog
from zzz_auction.characters import _imread_unicode, match_player_crops
from zzz_auction.models import AggregateClues, MatchState, PlayerSlot, StatRow
from zzz_auction.predictor import AuctionPredictor
from zzz_auction.vision import BoardVisionParser, MatchStateTracker, _parse_value


class OcrNumberTests(unittest.TestCase):
    def test_k_suffix_decimal_is_not_read_as_thousands(self) -> None:
        self.assertEqual(_parse_value("550.7K"), 550_700)
        self.assertEqual(_parse_value("1.25M"), 1_250_000)

    def test_full_width_comma_from_chinese_ocr(self) -> None:
        self.assertEqual(_parse_value("3,681，150"), 3_681_150)
        self.assertEqual(_parse_value("550，700"), 550_700)

    def test_clue_text_category_total_keeps_k_value(self) -> None:
        parser = BoardVisionParser()
        clues = AggregateClues()
        parser._apply_clue_text("战术装备类藏品的总价值为550.7K", clues)
        self.assertEqual(clues.by_category[1].total_value, 550_700)

        clues = AggregateClues()
        parser._apply_clue_text("战术装备类藏品的总价值为550,700", clues)
        self.assertEqual(clues.by_category[1].total_value, 550_700)


class PredictorRegressionTests(unittest.TestCase):
    def test_lone_category_total_is_soft_not_added_again(self) -> None:
        # Regression for the xingui R4 640万 jump: a category total with no
        # count/cell row used to be added on top of the sampled known items,
        # even though those items were never drawn by any constrained pool.
        catalog = CollectibleCatalog(venue="xingui")
        predictor = AuctionPredictor(catalog, seed=7)
        state = MatchState(
            venue="xingui",
            clues=AggregateClues(by_category={1: StatRow(total_value=550_700)}),
        )
        baseline = AuctionPredictor(catalog, seed=7).predict(
            MatchState(venue="xingui"), n_sim=500
        )
        result = predictor.predict(state, n_sim=500)
        self.assertGreater(result.expected_total, 1_500_000)
        self.assertLess(result.expected_total, baseline.expected_total * 1.15)
        self.assertLess(result.unknown_expected, 3_500_000)


class _FakeParser:
    def __init__(self, screen: str = "transition") -> None:
        self.screen = screen
        self.venues = 0
        self.player_calls = 0
        self.reset_calls = 0

    def detect_screen_and_header(self, *args, **kwargs):
        return (self.screen, 1, "", 100_000, 1_000_000)

    def parse_venue(self, frame):
        self.venues += 1
        return "fuhao"

    def match_players(self, frame):
        self.player_calls += 1
        return []

    def reset_parser_caches(self) -> None:
        self.reset_calls += 1

    def reset_debrief_stability(self) -> None:
        pass


class TrackerLifecycleTests(unittest.TestCase):
    def _frame(self) -> np.ndarray:
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def _tracker(
        self, screen: str, state: MatchState
    ) -> tuple[MatchStateTracker, _FakeParser]:
        parser = _FakeParser(screen)
        tracker = MatchStateTracker(parser)  # type: ignore[arg-type]
        tracker.state = state
        tracker._frame_changed = lambda _frame: True  # type: ignore[method-assign]
        return tracker, parser

    def test_transition_frame_freezes_previous_auction_state(self) -> None:
        state = MatchState(
            venue="fuhao",
            screen_type="board",
            in_auction=True,
            round_num=3,
            players=[PlayerSlot(seat=1, character_slug="wanzhou")],
        )
        tracker, _ = self._tracker("transition", state)
        result = tracker.update(self._frame())
        self.assertEqual(result.screen_type, "board")
        self.assertTrue(result.in_auction)
        self.assertEqual(result.round_num, 3)
        self.assertEqual(len(result.players), 1)

    def test_confirmed_idle_resets_after_five_seconds(self) -> None:
        state = MatchState(
            venue="fuhao",
            screen_type="board",
            in_auction=True,
            board_items=[],
            players=[PlayerSlot(seat=1, character_slug="wanzhou")],
        )
        tracker, parser = self._tracker("idle", state)
        tracker._venue_confirmed = True
        tracker._idle_since = time.time() - 6.0
        result = tracker.update(self._frame())
        self.assertEqual(result.screen_type, "idle")
        self.assertFalse(result.in_auction)
        self.assertEqual(result.players, [])
        self.assertEqual(result.venue, "fuhao")
        self.assertGreaterEqual(parser.reset_calls, 1)

    def test_begin_new_match_clears_stale_roster(self) -> None:
        state = MatchState(
            venue="fuhao",
            screen_type="board",
            in_auction=True,
            round_num=1,
            players=[PlayerSlot(seat=1, character_slug="kafka")],
        )
        tracker, _ = self._tracker("board", state)
        tracker._pending_players = [PlayerSlot(seat=1, character_slug="kafka")]
        tracker._roster_slugs = ("kafka",)
        tracker.begin_new_match()
        self.assertEqual(tracker.state.players, [])
        self.assertIsNone(tracker._pending_players)
        self.assertEqual(tracker._roster_slugs, ())

    def test_matching_confirm_clears_stale_roster(self) -> None:
        state = MatchState(
            venue="fuhao",
            screen_type="board",
            in_auction=True,
            players=[PlayerSlot(seat=1, character_slug="kafka")],
        )
        tracker, parser = self._tracker("matching_confirm", state)
        result = tracker.update(self._frame())
        self.assertEqual(parser.player_calls, 1)
        self.assertEqual(result.players, [])
        self.assertEqual(result.round_num, 0)


class AvatarConfidenceTests(unittest.TestCase):
    def test_ambiguous_slot_reports_zero_confidence_and_no_slug(self) -> None:
        image = _imread_unicode(Path("data/characters/01_wanzhou.png"), 1)
        self.assertIsNotNone(image)
        players = match_player_crops([image], threshold=0.50, margin=0.99)
        self.assertIsNone(players[0].character_slug)
        self.assertEqual(players[0].avatar_score, 0.0)
        self.assertTrue(players[0].warnings)


if __name__ == "__main__":
    unittest.main()
