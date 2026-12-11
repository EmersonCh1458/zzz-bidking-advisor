import unittest
from unittest.mock import patch

import numpy as np

from zzz_auction.advisor import _append_unique
from zzz_auction.catalog import CollectibleCatalog
from zzz_auction.models import AggregateClues, BoardItem, MatchState, PlayerSlot
from zzz_auction.predictor import AuctionPredictor
from zzz_auction.vision import BoardVisionParser, GRID_XS, GRID_YS


class RefMaxSoftConstraintTests(unittest.TestCase):
    def setUp(self):
        self.catalog = CollectibleCatalog()

    def predict(self, clues):
        state = MatchState(in_auction=True, clues=clues)
        return AuctionPredictor(self.catalog, seed=37).predict(state, n_sim=128)

    def test_ref_max_lowers_virtual_high_tail(self):
        baseline = self.predict(AggregateClues(total_items=6))
        capped = self.predict(AggregateClues(total_items=6, ref_max=3_200_000))
        self.assertLess(capped.expected_total, baseline.expected_total * 0.85)
        self.assertLessEqual(capped.p90, 3_600_000)
        self.assertTrue(any("参考上限" in note for note in capped.notes))

    def test_ref_max_below_floor_is_ignored(self):
        result = self.predict(
            AggregateClues(total_items=6, ref_min=4_000_000, ref_max=3_000_000)
        )
        self.assertFalse(any("参考上限" in note for note in result.notes))
        self.assertGreaterEqual(result.expected_total, 4_000_000)


class RefRangeParsingTests(unittest.TestCase):
    def test_split_halves_keep_the_50_in_1_150_000(self):
        self.assertEqual(
            BoardVisionParser._choose_ref_range(
                "1,100,000~3,580,000", "1,150,000", "3,580,000"
            ),
            (1_150_000, 3_580_000),
        )
        self.assertEqual(
            BoardVisionParser._choose_ref_range("", "1,150,000", "3,580,000"),
            (1_150_000, 3_580_000),
        )


class BoardItemEstimateTests(unittest.TestCase):
    def setUp(self):
        self.catalog = CollectibleCatalog()

    def test_exact_item_gets_exact_estimate(self):
        item = self.catalog.items[0]
        board_item = BoardItem(
            r0=0,
            c0=0,
            r1=item.rows - 1,
            c1=item.cols - 1,
            quality=item.quality,
            exact_item_id=item.item_id,
        )
        state = MatchState(
            in_auction=True,
            clues=AggregateClues(total_items=1),
            board_items=[board_item],
        )
        AuctionPredictor(self.catalog, seed=37).predict(state, n_sim=16)
        self.assertEqual(board_item.est_min, item.value)
        self.assertEqual(board_item.est_max, item.value)
        self.assertEqual(board_item.est_expected, item.value)
        self.assertIn(item.name, board_item.est_note)


class PlayerOverrideTests(unittest.TestCase):
    def setUp(self):
        from zzz_auction import server

        self.server = server
        self.engine = server.engine
        self._old_state = self.engine.tracker.state

    def tearDown(self):
        self.engine.tracker.state = self._old_state

    def test_override_locks_in_matching_phase_and_r1(self):
        request = self.server.PlayerOverrideReq(seat=2, character_slug="vivian")
        for state in (
            MatchState(screen_type="matching_confirm", in_auction=False),
            MatchState(in_auction=True, round_num=1),
        ):
            with self.subTest(round_num=state.round_num):
                state.players = [
                    PlayerSlot(seat=2, character_slug="miyabi", is_self=False)
                ]
                self.engine.tracker.state = state
                with patch.object(self.engine, "recompute", return_value=None):
                    self.server.override_player(request)
                self.assertTrue(self.server._can_override_players(state))
                player = state.players[0]
                self.assertEqual(player.character_slug, "vivian")
                self.assertTrue(player.manual_locked)

    def test_override_rejected_from_round_2(self):
        from fastapi import HTTPException

        state = MatchState(in_auction=True, round_num=2)
        state.players = [PlayerSlot(seat=2, character_slug="miyabi", is_self=False)]
        self.engine.tracker.state = state
        request = self.server.PlayerOverrideReq(seat=2, character_slug="vivian")
        with self.assertRaises(HTTPException) as raised:
            self.server.override_player(request)
        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(state.players[0].character_slug, "miyabi")


class WarningDedupTests(unittest.TestCase):
    def test_duplicate_warning_text_is_kept_once_in_order(self):
        alerts = []
        _append_unique(alerts, ["⚠ 威胁等级 high", "⚠ 威胁等级 high"])
        _append_unique(alerts, ["⚠ 菲欧妮可能抢拍", "⚠ 威胁等级 high"])
        self.assertEqual(alerts, ["⚠ 威胁等级 high", "⚠ 菲欧妮可能抢拍"])


class ClueTableCellTests(unittest.TestCase):
    def test_blank_and_icon_cells_skip_ocr(self):
        blank = np.zeros((22, 70), dtype=np.uint8)
        blank_hsv = np.zeros((22, 70, 3), dtype=np.uint8)
        self.assertFalse(
            BoardVisionParser._clue_cell_has_text(blank, blank_hsv, first_col=False)
        )

        icon = np.full((22, 60), 180, dtype=np.uint8)
        icon_hsv = np.zeros((22, 60, 3), dtype=np.uint8)
        icon_hsv[:, :, 1] = 220
        self.assertFalse(
            BoardVisionParser._clue_cell_has_text(icon, icon_hsv, first_col=True)
        )

    def test_title_and_text_cells_stay_ocr_eligible(self):
        title = np.full((22, 60), 235, dtype=np.uint8)
        title_hsv = np.zeros((22, 60, 3), dtype=np.uint8)
        self.assertTrue(
            BoardVisionParser._clue_cell_has_text(title, title_hsv, first_col=True)
        )

        text = np.zeros((22, 90), dtype=np.uint8)
        text[6:16, 12:40] = 230
        self.assertTrue(
            BoardVisionParser._clue_cell_has_text(
                text, np.zeros((22, 90, 3), dtype=np.uint8), first_col=False
            )
        )


class MultiCellRevealTests(unittest.TestCase):
    def test_internal_sprite_seams_do_not_make_a_dashed_cell(self):
        hsv = np.zeros((720, 1280, 3), dtype=np.uint8)
        x0, x1 = int(round(GRID_XS[0])), int(round(GRID_XS[1]))
        y0, y1 = int(round(GRID_YS[0])), int(round(GRID_YS[1]))
        pattern = np.array([20, 200] * 40, dtype=np.uint8)[: x1 - x0 - 12]
        hsv[y0 + 1 : y0 + 4, x0 + 6 : x1 - 6, 2] = pattern
        hsv[y1 - 3 : y1, x0 + 6 : x1 - 6, 2] = pattern
        hsv[y0 + 6 : y1 - 6, x0 + 1 : x0 + 4, 2] = 120
        hsv[y0 + 6 : y1 - 6, x1 - 3 : x1, 2] = 120
        self.assertFalse(BoardVisionParser._is_dashed_single_cell(None, hsv, 0, 0))

    def test_different_cell_colours_merge_without_trench(self):
        parser = object.__new__(BoardVisionParser)
        parser.sprites = []
        parser.templates = {}
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        colours = [
            (180, 40, 40),
            (40, 180, 40),
            (40, 40, 180),
            (180, 180, 40),
            (40, 180, 180),
            (180, 40, 180),
        ]
        cells = [(r, c) for r in (0, 1) for c in (9, 10, 11)]
        for colour, (r, c) in zip(colours, cells):
            y0, y1 = int(round(GRID_YS[r])), int(round(GRID_YS[r + 1]))
            x0, x1 = int(round(GRID_XS[c])), int(round(GRID_XS[c + 1]))
            frame[y0:y1, x0:x1] = colour
        items = parser.parse_board(frame)
        self.assertEqual(len(items), 1)
        self.assertEqual(
            (items[0].r0, items[0].c0, items[0].r1, items[0].c1), (0, 9, 1, 11)
        )


if __name__ == "__main__":
    unittest.main()
