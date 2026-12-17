"""Regression tests for the findings of the 2026-12-08 playtest run.

Each class maps to one numbered fix step so a failure points at the step that
regressed.  See ``playtest/logs/run_20261208_231832.log`` for the raw run.
"""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from zzz_auction.advisor import _phase_banner
from zzz_auction.catalog import CollectibleCatalog
from zzz_auction.models import (
    AggregateClues,
    BoardItem,
    FinalBidState,
    MatchState,
    PredictionResult,
)
from zzz_auction.policy import (
    _align_target,
    _press_path,
    load_venue_economics,
    plan_final_bid,
)
from zzz_auction.predictor import AuctionPredictor
from zzz_auction.vision import GRID_XS, GRID_YS, BoardVisionParser


class DashedAnchorGeometryTests(unittest.TestCase):
    """Step 1: a dashed anchor that cannot exist must never zero the estimate.

    A dashed clue only reveals the top-left cell of an item.  When that cell
    lies inside a revealed rectangle, every sampled layout collided with the
    solid block, every sample was rejected, and the predictor reported an
    expected total of 0 (ess == n_sim, histogram mass only in the lowest bin).
    """

    def setUp(self):
        self.catalog = CollectibleCatalog()

    def predict(self, board, n_sim=256):
        state = MatchState(
            in_auction=True,
            clues=AggregateClues(),
            board_items=list(board),
        )
        return AuctionPredictor(self.catalog, seed=37).predict(state, n_sim=n_sim)

    def test_dashed_anchor_inside_solid_block_is_ignored(self):
        board = [
            BoardItem(r0=2, c0=0, r1=4, c1=3),  # 3x4 grey outline
            BoardItem(r0=3, c0=1, r1=3, c1=1, has_outline=False, quality=4),
            BoardItem(r0=8, c0=8, r1=8, c1=8, has_outline=False, quality=3),
        ]
        result = self.predict(board)

        self.assertGreater(result.expected_total, 0.0)
        self.assertGreater(result.p50, 0.0)
        self.assertGreater(result.effective_sample_size, 0.0)
        self.assertTrue(any("几何冲突" in note for note in result.notes), result.notes)
        # The impossible anchor must not contribute an item estimate.
        self.assertEqual(len(result.item_estimates), 2)

    def test_out_of_bounds_dashed_anchor_is_ignored(self):
        board = [
            BoardItem(r0=0, c0=0, r1=1, c1=1, quality=4),
            BoardItem(r0=11, c0=13, r1=11, c1=13, has_outline=False, quality=2),
        ]
        result = self.predict(board)

        self.assertGreater(result.expected_total, 0.0)
        self.assertTrue(any("几何冲突" in note for note in result.notes), result.notes)
        self.assertEqual(len(result.item_estimates), 1)

    def test_valid_dashed_anchor_is_kept(self):
        item = self.catalog.items[0]
        board = [
            BoardItem(
                r0=0,
                c0=0,
                r1=item.rows - 1,
                c1=item.cols - 1,
                quality=item.quality,
                exact_item_id=item.item_id,
            ),
            BoardItem(r0=5, c0=5, r1=5, c1=5, has_outline=False, quality=3),
        ]
        result = self.predict(board, n_sim=128)

        self.assertGreater(result.expected_total, 0.0)
        self.assertFalse(any("几何冲突" in note for note in result.notes), result.notes)
        self.assertEqual(len(result.item_estimates), 2)

    def test_drop_dashed_retry_ignores_every_dashed_cell(self):
        item = self.catalog.items[0]
        board = [
            BoardItem(
                r0=0,
                c0=0,
                r1=item.rows - 1,
                c1=item.cols - 1,
                quality=item.quality,
                exact_item_id=item.item_id,
            ),
            BoardItem(r0=5, c0=5, r1=5, c1=5, has_outline=False, quality=3),
        ]
        state = MatchState(
            in_auction=True, clues=AggregateClues(), board_items=list(board)
        )
        result = AuctionPredictor(self.catalog, seed=37)._predict(
            state, 64, use_combinations=False, drop_dashed=True
        )

        self.assertEqual(len(result.item_estimates), 1)
        self.assertGreater(result.expected_total, 0.0)
        self.assertTrue(
            any("已忽略全部虚线线索格" in note for note in result.notes), result.notes
        )


class DashedCategoryIconTests(unittest.TestCase):
    """Step 2: a dashed cell that carries a category icon must lock category_id.

    ``parse_board`` used to skip the icon match for every dashed cell, so the
    five icon-bearing dashed cells of the playtest run all came back with
    ``category_id=None`` and the predictor had to keep the whole quality pool.
    """

    def _parser(self):
        parser = object.__new__(BoardVisionParser)
        parser.sprites = []
        parser.templates = {}
        return parser

    @staticmethod
    def _frame(r0, c0, r1, c1, colour=(40, 40, 180)):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        y0, y1 = int(round(GRID_YS[r0])), int(round(GRID_YS[r1 + 1]))
        x0, x1 = int(round(GRID_XS[c0])), int(round(GRID_XS[c1 + 1]))
        frame[y0:y1, x0:x1] = colour
        return frame

    def test_dashed_single_cell_keeps_the_icon_category(self):
        parser = self._parser()
        frame = self._frame(0, 9, 0, 9)
        with (
            patch.object(
                BoardVisionParser, "_is_dashed_single_cell", return_value=True
            ),
            patch.object(
                BoardVisionParser, "_match_category_icon", return_value=4
            ) as match,
        ):
            items = parser.parse_board(frame)

        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertFalse(item.has_outline)
        self.assertEqual(item.category_id, 4)
        self.assertEqual(match.call_args.args[1:], (0, 9, 0, 9))

    def test_multi_cell_dashed_box_matches_the_icon_on_the_drawn_box(self):
        parser = self._parser()
        frame = self._frame(0, 9, 1, 11)
        with (
            patch.object(BoardVisionParser, "_is_dashed_border", return_value=True),
            patch.object(
                BoardVisionParser, "_match_category_icon", return_value=6
            ) as match,
        ):
            items = parser.parse_board(frame)

        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertFalse(item.has_outline)
        # Collapsed to the top-left anchor, but the icon was read from the box
        # that is actually drawn on screen.
        self.assertEqual((item.r0, item.c0, item.r1, item.c1), (0, 9, 0, 9))
        self.assertEqual(item.category_id, 6)
        self.assertEqual(match.call_args.args[1:], (0, 9, 1, 11))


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


class FinalBidReachabilityTests(unittest.TestCase):
    """Step 3: a raise target must be reachable with the venue step buttons.

    The +/- buttons edit the pending bid relative to the current bid, so
    rounding the target to a multiple of the smallest step from zero produced
    prices the player could never enter (富豪场 600,000 -> "加价至 1,000,000
    （+400,000）" while the buttons only offer -500k / +500k / +2M).
    """

    def test_fuhao_target_is_reachable_from_the_current_bid(self):
        steps = (-500_000, 500_000, 2_000_000)
        # The old snap rounded the desired 1,100,000 up to the 500k grid from
        # zero and reported 1,500,000 (+900,000) -- a price no button can dial
        # in from 600,000, where the buttons are -500k / +500k / +2M.
        target = _align_target(600_000, 600_000, steps, 1_500_000)
        self.assertNotEqual(target, 1_500_000)
        self.assertIsNotNone(_press_path(600_000, target, steps))
        self.assertEqual(target, 1_600_000)
        self.assertEqual(_press_path(600_000, target, steps), [500_000, 500_000])

    def test_xingui_target_is_reachable_from_the_current_bid(self):
        steps = (-250_000, 250_000, 1_000_000)
        # 600,000 -> 1,000,000 needs a 400,000 move, which the buttons cannot
        # make; the nearest reachable price above the 1,000,000 minimum is
        # 1,100,000 (two presses of +250,000).
        target = _align_target(600_000, 1_000_000, steps, 2_000_000)
        self.assertEqual(target, 1_100_000)
        self.assertEqual(_press_path(600_000, target, steps), [250_000, 250_000])

    def test_unreachable_ceiling_still_raises_to_a_legal_price(self):
        steps = (-500_000, 500_000, 2_000_000)
        # Prediction far below the table minimum: the ceiling is clamped to the
        # minimum, so the target must be the smallest reachable legal price.
        target = _align_target(600_000, 1_500_000, steps, 100_000)
        self.assertEqual(target, 1_600_000)
        self.assertIsNotNone(_press_path(600_000, target, steps))

    def test_plan_reports_the_button_path_and_never_an_undialable_price(self):
        econ = load_venue_economics("fuhao")
        state = MatchState(
            venue="fuhao",
            final_bid_state=FinalBidState(
                my_bid=600_000,
                min_bid=600_000,
                remaining_bids=4,
                max_bids=5,
            ),
        )
        plan = plan_final_bid(make_prediction(3_000_000), state, econ)
        self.assertEqual(plan.action, "raise")
        self.assertEqual(plan.target_bid, 1_600_000)
        self.assertEqual(plan.increment, 1_000_000)
        self.assertEqual(list(plan.press_path), [500_000, 500_000])
        self.assertIn("按 +500,000、+500,000", plan.instruction)

    def test_press_path_reports_unreachable_targets(self):
        steps = (-500_000, 500_000, 2_000_000)
        self.assertIsNone(_press_path(600_000, 1_000_000, steps))
        self.assertEqual(_press_path(600_000, 600_000, steps), [])
        self.assertEqual(_press_path(600_000, 2_600_000, steps), [2_000_000])
        # 12,500,000 needs at least seven presses (+2M x6 and +500k).
        self.assertIsNone(_press_path(600_000, 13_100_000, steps))
        self.assertIsNotNone(_press_path(600_000, 13_100_000, steps, max_presses=7))


class ReferenceScopeTests(unittest.TestCase):
    """Step 4: the reference floor is whole-box, ``known_min`` is not.

    The game's reference range estimates the entire box while ``known_min``
    only sums the revealed items, so comparing the two fired a "check the
    board" warning in nearly every match (ref_min / truth was 0.04..0.73 in
    the playtest settlements, never above 1.0).  The comparison must be
    whole-box vs whole-box: the posterior P10 against ``ref_min``.
    """

    def setUp(self):
        self.catalog = CollectibleCatalog()

    def _board(self):
        item = self.catalog.items[0]
        return [
            BoardItem(
                r0=0,
                c0=0,
                r1=item.rows - 1,
                c1=item.cols - 1,
                quality=item.quality,
                exact_item_id=item.item_id,
            ),
            BoardItem(r0=2, c0=0, r1=4, c1=3),  # 3x4 grey outline
        ]

    def predict(self, ref_min=None, ref_max=None, n_sim=256):
        state = MatchState(
            in_auction=True,
            clues=AggregateClues(ref_min=ref_min, ref_max=ref_max),
            board_items=self._board(),
        )
        return AuctionPredictor(self.catalog, seed=37).predict(state, n_sim=n_sim)

    def test_reference_floor_above_revealed_sum_is_not_a_warning(self):
        base = self.predict()
        ref_min = int(base.known_min) + 50_000
        result = self.predict(ref_min=ref_min)

        # Preconditions: exactly the situation the old note complained about,
        # while the posterior itself clears the floor.
        self.assertLess(result.known_min, ref_min)
        self.assertGreaterEqual(result.p10, ref_min)
        self.assertFalse(any("解析下限" in note for note in result.notes), result.notes)
        self.assertFalse(any("参考下限" in note for note in result.notes), result.notes)
        self.assertFalse(any("缩略图" in note for note in result.notes), result.notes)

    def test_note_fires_only_when_the_posterior_falls_below_the_floor(self):
        result = self.predict(ref_min=80_000_000)

        self.assertTrue(
            any("整盒参考下限" in note for note in result.notes), result.notes
        )
        self.assertTrue(any("P10" in note for note in result.notes), result.notes)
        self.assertGreaterEqual(result.p10, 80_000_000)
        self.assertFalse(any("解析下限" in note for note in result.notes), result.notes)
        self.assertFalse(any("缩略图" in note for note in result.notes), result.notes)

    def test_reversed_reference_bounds_are_ignored_not_lifted(self):
        base = self.predict()
        result = self.predict(ref_min=80_000_000, ref_max=5_000_000)

        self.assertEqual(result.expected_total, base.expected_total)
        self.assertEqual(result.p10, base.p10)
        self.assertTrue(
            any("参考区间异常" in note for note in result.notes), result.notes
        )
        self.assertFalse(
            any("整盒参考下限" in note for note in result.notes), result.notes
        )

    def test_negative_reference_bound_is_ignored(self):
        base = self.predict()
        result = self.predict(ref_min=-1, ref_max=5_000_000)

        self.assertEqual(result.expected_total, base.expected_total)
        self.assertTrue(
            any("参考区间异常" in note for note in result.notes), result.notes
        )


class ReferenceScopeUiTests(unittest.TestCase):
    """Step 4 (UI): both scopes must be labelled where they are displayed."""

    def test_hud_and_index_label_both_scopes(self):
        static = Path(__file__).resolve().parents[1] / "src" / "zzz_auction" / "static"
        hud = (static / "hud.html").read_text(encoding="utf-8")
        index = (static / "index.html").read_text(encoding="utf-8")

        self.assertIn("整盒参考区间", hud)
        self.assertIn("已揭示口径", hud)
        self.assertIn("整盒参考区间 OCR", index)
        self.assertIn("已揭示口径 下界~上界", index)
        self.assertIn("valKnownRange", index)


class PhaseBannerTests(unittest.TestCase):
    """Step 5: the banner is what the HUD shows, so it must never print None."""

    def test_unknown_venue_and_round_are_readable(self):
        # MatchState.venue is a plain str, so "unknown" arrives as "".
        state = MatchState(in_auction=False, venue="", round_num=0)
        banner = _phase_banner(state, load_venue_economics("fuhao"))
        self.assertIn("场馆未识别", banner)
        self.assertIn("R?", banner)
        self.assertNotIn("None", banner)

    def test_final_and_snipe_window_banners(self):
        econ = load_venue_economics("fuhao")
        final = _phase_banner(
            MatchState(in_auction=True, venue="fuhao", round_num=5, phase="出价阶段"),
            econ,
        )
        self.assertTrue(final.startswith("富豪场｜最终拍卖｜出价阶段"), final)

        r2 = _phase_banner(
            MatchState(in_auction=True, venue="fuhao", round_num=2, phase="线索购买"),
            econ,
        )
        self.assertIn("R2｜线索购买", r2)
        self.assertIn("抢拍窗口：全局仅 1 次", r2)


class HudInstructionTests(unittest.TestCase):
    """Step 5: the HUD must show the instruction, not only the metrics.

    ``/api/state`` has always carried the whole advice block; the floating HUD
    only rendered ``alerts[0]``, so the player never saw the action, the target
    price or the remaining bid quota.
    """

    STATIC = Path(__file__).resolve().parents[1] / "src" / "zzz_auction" / "static"
    HARNESS = Path(__file__).resolve().parent / "hud_render_harness.js"

    def test_hud_has_an_instruction_row(self):
        hud = (self.STATIC / "hud.html").read_text(encoding="utf-8")
        for needle in (
            'id="actTag"',
            'id="actText"',
            'id="actTail"',
            'id="snipe"',
            "final_bid",
            "target_bid",
            "remaining_bids",
            "press_path",
            "clue_buy",
            "clue_auction",
            "phase_banner",
            "should_snipe",
        ):
            self.assertIn(needle, hud)

    def test_index_final_bid_line_shows_target_and_presses(self):
        index = (self.STATIC / "index.html").read_text(encoding="utf-8")
        self.assertIn("fb.target_bid", index)
        self.assertIn("fb.press_path", index)
        self.assertIn("抢拍已触发 · 即将进入最终拍卖", index)
        self.assertIn("建议上限", index)

    @unittest.skipUnless(
        shutil.which("node"), "node is required for the HUD render harness"
    )
    def test_hud_triggered_snipe_phase_shows_defense_not_wait(self):
        triggered = self._payload(
            {
                "venue": {"key": "fuhao", "name": "富豪场"},
                "round": 4,
                "phase": "抢拍阶段",
                "phase_banner": "富豪场｜R4｜抢拍阶段｜抢拍已触发 · 即将进入最终拍卖",
                "alerts": [],
                "clue_buy": {"action": "wait"},
                "clue_auction": {"action": "wait"},
                "final_bid": {"action": "wait", "instruction": "等待最终拍卖识别"},
                "snipe": {
                    "triggered": True,
                    "decision": "triggered",
                    "label": "抢拍已触发",
                    "tone": "warn",
                    "should_snipe": False,
                    "cost": 200_000,
                    "early_bid_cost": 200_000,
                    "success_probability": 0.0,
                    "reason": "抢拍已触发 · 即将进入最终拍卖",
                    "reason_short": "抢拍已触发 · 即将进入最终拍卖",
                    "expected_total": 3_000_000,
                    "recommended_bid_fair": 2_600_000,
                },
            },
            round_num=4,
            phase="抢拍阶段",
        )
        (out,) = self._render([triggered])
        self.assertEqual(out["actTag"]["textContent"], "抢拍已触发")
        self.assertIn("抢拍已触发 · 即将进入最终拍卖", out["actText"]["textContent"])
        self.assertIn("E[V]", out["actTail"]["textContent"])
        self.assertIn("建议上限", out["actTail"]["textContent"])
        self.assertEqual(out["actionRow"]["className"], "row3 warn")
        self.assertFalse(out["snipe"]["hidden"])
        self.assertEqual(out["snipe"]["textContent"], "抢拍已触发")
        rendered = json.dumps(out, ensure_ascii=False)
        self.assertNotIn("先观察", rendered)
        self.assertNotIn("观望抢拍", rendered)
        self.assertNotIn("放弃抢拍", rendered)
        self.assertNotIn("建议抢拍", rendered)

    @staticmethod
    def _payload(advice, **state):
        base = {
            "in_auction": True,
            "round_num": 1,
            "phase": "线索购买",
            "screen_type": "board",
            "board_items": [],
            "clues": {"ref_min": 1_000_000, "ref_max": 3_000_000},
        }
        base.update(state)
        return {
            "state": base,
            "prediction": {
                "expected_total": 3_000_000,
                "p25": 2_000_000,
                "p75": 4_000_000,
                "recommended_bid_fair": 2_600_000,
                "known_min": 500_000,
                "known_max": 900_000,
            },
            "capture": {"running": True},
            "meta": {"venues": [{"id": "fuhao", "name": "富豪场"}], "venue": "fuhao"},
            "advice": advice,
        }

    def _render(self, payloads):
        node = shutil.which("node")
        self.assertIsNotNone(node, "node is required for the HUD render harness")
        with tempfile.TemporaryDirectory() as tmp:
            payload_path = Path(tmp) / "payloads.json"
            payload_path.write_text(json.dumps(payloads), encoding="utf-8")
            proc = subprocess.run(
                [
                    node,
                    str(self.HARNESS),
                    str(self.STATIC / "hud.html"),
                    str(payload_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=60,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    @unittest.skipUnless(
        shutil.which("node"), "node is required for the HUD render harness"
    )
    def test_hud_renders_every_advice_block(self):
        raise_final = self._payload(
            {
                "venue": {"key": "fuhao", "name": "富豪场"},
                "round": 5,
                "phase": "出价阶段",
                "phase_banner": "富豪场｜最终拍卖｜出价阶段｜12s｜已投入 22000",
                "alerts": ["菲欧妮在场：警惕 R2~R4 抢拍截断"],
                "clue_buy": {"action": "wait"},
                "clue_auction": {"action": "wait"},
                "final_bid": {
                    "action": "raise",
                    "instruction": "加价至 1,600,000（+1,000,000，按 +500,000、+500,000），还剩 4 次",
                    "target_bid": 1_600_000,
                    "increment": 1_000_000,
                    "remaining_bids": 4,
                    "max_bids": 5,
                    "reason": "增量 E[V-出价] 高于放弃分红",
                    "press_path": [500_000, 500_000],
                },
                "snipe": None,
            },
            round_num=5,
            phase="出价阶段",
            countdown_sec=12,
        )
        buy_with_snipe = self._payload(
            {
                "venue": {"key": "fuhao", "name": "富豪场"},
                "round": 2,
                "phase": "线索购买",
                "phase_banner": "富豪场｜R2｜线索购买｜20s｜抢拍窗口：全局仅 1 次",
                "alerts": [],
                "clue_buy": {
                    "action": "buy",
                    "card_index": 2,
                    "reason": "S级线索，条件期望增益约 1,234,567",
                    "net_gain": 123_456.0,
                },
                "clue_auction": {"action": "wait"},
                "final_bid": {"action": "wait", "instruction": "等待最终拍卖识别"},
                "snipe": {
                    "should_snipe": True,
                    "cost": 300_000,
                    "success_probability": 0.62,
                    "reason": "后验 P50 远高于抢拍底价",
                },
            },
            round_num=2,
            phase="线索购买",
            countdown_sec=20,
        )
        locked_auction = self._payload(
            {
                "venue": {"key": "xingui", "name": "新贵场"},
                "round": 3,
                "phase": "线索拍卖",
                "phase_banner": "新贵场｜R3｜线索拍卖｜15s",
                "alerts": [],
                "clue_buy": {"action": "wait"},
                "clue_auction": {
                    "action": "locked",
                    "card_index": 1,
                    "current_bid": 40_000,
                    "max_wtp": 52_000,
                    "reason": "该卡已被对手领先锁定，本窗口不能切换",
                    "locked": True,
                },
                "final_bid": {"action": "wait"},
                "snipe": {
                    "should_snipe": False,
                    "cost": 100_000,
                    "success_probability": 0.2,
                    "reason": "后验不足以覆盖抢拍成本",
                },
            },
            round_num=3,
            phase="线索拍卖",
        )
        abandon = self._payload(
            {
                "venue": {"key": "fuhao", "name": "富豪场"},
                "round": 5,
                "phase": "出价阶段",
                "phase_banner": "富豪场｜最终拍卖｜出价阶段｜5s",
                "alerts": [],
                "clue_buy": {"action": "wait"},
                "clue_auction": {"action": "wait"},
                "final_bid": {
                    "action": "abandon",
                    "instruction": "放弃加价，接受 25% 分红（约 123,456）",
                    "target_bid": 600_000,
                    "remaining_bids": 2,
                    "max_bids": 5,
                    "reason": "增量 E[V-出价] 低于放弃分红",
                    "press_path": [],
                },
                "snipe": None,
            },
            round_num=5,
            phase="出价阶段",
        )
        no_advice = self._payload(None, in_auction=True)

        final, buy, locked, drop, idle = self._render(
            [raise_final, buy_with_snipe, locked_auction, abandon, no_advice]
        )

        # Final auction: action, target price, remaining quota and the exact
        # button sequence must all be on screen.
        self.assertEqual(final["actTag"]["textContent"], "加价")
        self.assertEqual(final["actTag"]["className"], "act-tag good")
        self.assertIn("加价至 1,600,000", final["actText"]["textContent"])
        self.assertEqual(final["actTail"]["textContent"], "目标 160万 · 余 4/5")
        self.assertIn("按 +500,000、+500,000", final["actText"]["title"])
        self.assertEqual(final["actionRow"]["className"], "row3 good")
        # The banner drops the venue (the chip shows it) and keeps the rest.
        self.assertEqual(
            final["phase"]["textContent"], "最终拍卖｜出价阶段｜12s｜已投入 22000"
        )
        self.assertTrue(final["alert"]["textContent"].startswith("⚠ "))
        self.assertTrue(final["snipe"]["hidden"])

        # Clue buy + snipe recommendation.
        self.assertEqual(buy["actTag"]["textContent"], "买线索 #2")
        self.assertEqual(buy["actTail"]["textContent"], "净增益 12万")
        self.assertFalse(buy["snipe"]["hidden"])
        self.assertEqual(buy["snipe"]["className"], "snipe on")
        self.assertEqual(buy["snipe"]["textContent"], "⚡抢拍 30万 · 62%")
        self.assertEqual(
            buy["phase"]["textContent"], "R2｜线索购买｜20s｜抢拍窗口：全局仅 1 次"
        )

        # Locked clue card and a snipe that is not worth it.
        self.assertEqual(locked["actTag"]["textContent"], "锁仓 #1")
        self.assertEqual(locked["actTag"]["className"], "act-tag warn")
        self.assertEqual(locked["actTail"]["textContent"], "")
        self.assertEqual(locked["snipe"]["textContent"], "抢拍不宜")
        self.assertEqual(locked["snipe"]["className"], "snipe")

        # Abandon: the HUD must say so in red.
        self.assertEqual(drop["actTag"]["textContent"], "放弃加价")
        self.assertEqual(drop["actionRow"]["className"], "row3 bad")
        self.assertEqual(drop["actTail"]["textContent"], "目标 60万 · 余 2/5")

        # No advice yet: nothing may look like a recommendation.
        self.assertEqual(idle["actTag"]["textContent"], "观望")
        self.assertEqual(idle["actText"]["textContent"], "当前阶段无操作建议")
        self.assertTrue(idle["snipe"]["hidden"])

    def test_index_shows_debrief_quality_counts_and_confidence(self):
        # The web console must show the same settlement ground truth as the
        # HUD: per-quality counts, the confidence and the box truth.
        index = (self.STATIC / "index.html").read_text(encoding="utf-8")
        self.assertIn("品质盘点 C/B/A/S/Z", index)
        self.assertIn("quality_counts_confidence", index)
        self.assertIn("实际总价值", index)

    @unittest.skipUnless(
        shutil.which("node"), "node is required for the HUD render harness"
    )
    def test_hud_shows_debrief_truth_and_quality_counts(self):
        def settled(confidence):
            return self._payload(
                {
                    "venue": {"key": "fuhao", "name": "富豪场"},
                    "round": 5,
                    "phase": "结算",
                    "phase_banner": "富豪场｜R5｜结算",
                    "alerts": [],
                    "clue_buy": {"action": "wait"},
                    "clue_auction": {"action": "wait"},
                    "final_bid": {
                        "action": "wait",
                        "instruction": "结算中，核对盲盒价值与分红",
                        "remaining_bids": 5,
                        "max_bids": 5,
                    },
                    "snipe": None,
                },
                screen_type="debrief",
                phase="结算",
                round_num=5,
                debrief={
                    "outcome": "won",
                    "winner_name": "东东",
                    "box_value": 1_403_350,
                    "winner_cost": 5_218_000,
                    "winner_profit": -392_000,
                    "quality_counts": {"1": 12, "2": 14, "3": 10, "4": 1, "5": 2},
                    "quality_counts_confidence": confidence,
                    "is_complete": True,
                },
            )

        high, low, restored = self._render(
            [settled("high"), settled("low"), self._payload(None)]
        )

        # The posterior row turns into the revealed settlement truth.
        self.assertEqual(high["kExpected"]["textContent"], "实际总价值")
        self.assertEqual(high["expected"]["textContent"], "140.3万")
        self.assertEqual(high["kBid"]["textContent"], "获拍者净利")
        self.assertEqual(high["bid"]["textContent"], "-39.2万")
        self.assertEqual(high["bid"]["className"], "bad")
        self.assertEqual(high["ref"]["textContent"], "12·14·10·1·2")
        self.assertIn("C级 12", high["ref"]["title"])
        self.assertIn("39", high["intel"]["innerHTML"])
        self.assertIn("✓", high["intel"]["innerHTML"])
        self.assertEqual(high["actTag"]["textContent"], "落槌")
        self.assertIn("BID WON", high["actText"]["textContent"])
        self.assertEqual(high["actTail"]["textContent"], "已写入结算记录")

        # Low confidence: the tally is amber with an explicit warning.
        self.assertEqual(low["intel"]["className"], "intel warn")
        self.assertIn("不一致", low["intel"]["innerHTML"])

        # Outside the debrief the posterior labels and bid color come back.
        self.assertEqual(restored["kExpected"]["textContent"], "期望总价值")
        self.assertEqual(restored["kBid"]["textContent"], "建议上限")
        self.assertEqual(restored["bid"]["className"], "green")


if __name__ == "__main__":
    unittest.main()
