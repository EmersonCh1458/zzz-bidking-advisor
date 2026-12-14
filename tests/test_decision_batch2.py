from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from zzz_auction.advisor import advise_clue_auction, advise_clue_buy
from zzz_auction.behavior import BehaviorAccountant
from zzz_auction.models import (
    BoardItem,
    ClueOffer,
    MatchState,
    PlayerSlot,
    PredictionResult,
)
from zzz_auction.vision import BoardVisionParser, parse_clue_structure, parse_offer_text
from zzz_auction.yolo_locator import (
    Box,
    ViewportTransform,
    _filter_by_side,
    complete_equidistant,
)

MOBILE_DIR = Path(r"E:\zzzpredictor\colab_bundle\v2_raw_stage\mobile_raw_1080p")


def _prediction(p50: float = 1_000_000.0) -> PredictionResult:
    return PredictionResult(
        expected_total=p50,
        median_total=p50,
        p10=p50 * 0.5,
        p25=p50 * 0.75,
        p75=p50 * 1.25,
        p90=p50 * 1.5,
        known_expected=p50 * 0.3,
        known_min=p50 * 0.2,
        known_max=p50 * 0.4,
        unknown_expected=p50 * 0.7,
        estimated_total_cells=40,
        revealed_cells=12,
        unknown_cells=28,
        recommended_bid_safe=p50 * 0.6,
        recommended_bid_fair=p50 * 0.75,
        simulations=400,
        effective_sample_size=300,
    )


def _offer(**kwargs) -> ClueOffer:
    base = dict(
        card_index=1,
        offer_type="auction",
        quality=4,
        price=6000,
        current_bid=6000,
        high_bid=6000,
        text="",
    )
    base.update(kwargs)
    return ClueOffer(**base)


class ClueStructureTests(unittest.TestCase):
    def test_highest_quality_full_info(self):
        parsed = parse_clue_structure("显示1件最高品质藏品的完整信息")
        self.assertEqual(parsed["target_scope"], "highest_quality")
        self.assertEqual(parsed["reveal_count"], 1)
        self.assertEqual(parsed["reveal_dims"], ["full"])

    def test_specific_quality_and_outline(self):
        parsed = parse_clue_structure("显示2件S级藏品的轮廓")
        self.assertEqual(parsed["target_scope"], "specific_quality")
        self.assertEqual(parsed["target_value"], "S")
        self.assertEqual(parsed["reveal_count"], 2)
        self.assertEqual(parsed["reveal_dims"], ["outline"])

    def test_specific_category_quality(self):
        parsed = parse_clue_structure("显示收藏纪念品类全部藏品的品质")
        self.assertEqual(parsed["target_scope"], "specific_category")
        self.assertEqual(parsed["target_value"], 5)
        self.assertTrue(parsed["reveal_dims"])

    def test_specific_size(self):
        parsed = parse_clue_structure("显示1件2×2尺寸的藏品信息")
        self.assertEqual(parsed["target_scope"], "specific_size")
        self.assertEqual(parsed["target_value"], 4)
        self.assertIn("cell_size", parsed["reveal_dims"])

    def test_leader_seat_badge(self):
        parsed = parse_clue_structure("3P 领先 · 当前最高价 12,000")
        self.assertEqual(parsed["current_bidder_seat"], 3)
        self.assertEqual(parsed["purchased"], False)

    def test_parse_offer_text_fills_structure(self):
        parsed = parse_offer_text(
            "显示1件S级藏品的完整信息 价格 6,000 1P 领先",
            card_index=2,
            offer_type="auction",
            price=6000,
            current_bid=6000,
        )
        self.assertEqual(parsed.target_scope, "specific_quality")
        self.assertEqual(parsed.target_value, "S")
        self.assertEqual(parsed.reveal_count, 1)
        self.assertIn("full", parsed.reveal_dims)
        self.assertEqual(parsed.current_bidder_seat, 1)
        self.assertIn("S级", parsed.raw_text)


class AdvisorStructuredTests(unittest.TestCase):
    def test_self_leader_suppresses_rebid(self):
        state = MatchState(venue="xingui", round_num=2, phase="线索拍卖")
        offer = _offer(current_bidder_seat=1, leader="1P")
        advice = advise_clue_auction(state, _prediction(), offer)
        self.assertEqual(advice["action"], "hold")
        self.assertTrue(advice["suppressed"])

    def test_exhausted_quality_lowers_gain(self):
        fresh = MatchState(venue="xingui", round_num=1, phase="线索购买")
        offer = _offer(
            offer_type="buy",
            current_bid=0,
            target_scope="specific_quality",
            target_value="C",
            reveal_count=2,
            reveal_dims=["quality"],
        )
        before = advise_clue_buy(fresh, _prediction(), [offer])
        miyabi = MatchState(
            venue="xingui",
            round_num=1,
            phase="线索购买",
            players=[PlayerSlot(seat=1, character_slug="miyabi", is_self=True)],
        )
        after = advise_clue_buy(miyabi, _prediction(), [offer])
        self.assertGreater(
            before["offers"][0]["structured_eig"],
            after["offers"][0]["structured_eig"],
        )

    def test_structured_fields_exposed(self):
        state = MatchState(venue="xingui", round_num=2, phase="线索购买")
        offer = _offer(
            offer_type="buy",
            current_bid=0,
            target_scope="random",
            reveal_count=3,
            reveal_dims=["quality", "category"],
        )
        row = advise_clue_buy(state, _prediction(), [offer])["offers"][0]
        self.assertEqual(row["target_scope"], "random")
        self.assertEqual(row["reveal_count"], 3)
        self.assertEqual(row["reveal_dims"], ["quality", "category"])


class YoloRuleTests(unittest.TestCase):
    def test_side_rule(self):
        board = Box(200, 120, 900, 650, 0.9, "board_grid")
        boxes = [
            Box(950, 300, 1180, 420, 0.8, "clue_card"),
            Box(100, 300, 160, 360, 0.8, "player_avatar"),
            Box(150, 300, 400, 420, 0.7, "clue_card"),  # left of board: reject
            Box(950, 300, 1100, 360, 0.7, "player_avatar"),  # right: reject
        ]
        right, left = _filter_by_side(boxes, board)
        self.assertEqual([b.label for b in right], ["clue_card"])
        self.assertEqual([b.label for b in left], ["player_avatar"])

    def test_equidistant_fill(self):
        boxes = [
            Box(90, 200, 140, 240, 0.8, "player_avatar"),
            Box(90, 400, 140, 440, 0.8, "player_avatar"),
        ]
        filled = complete_equidistant(
            boxes, max_count=4, y_min=0, y_max=800, label="player_avatar"
        )
        self.assertEqual(len(filled), 4)
        synthetic = sorted(b.cy for b in filled if b.synthetic)
        self.assertEqual(len(synthetic), 2)
        gaps = [b.cy for b in sorted(filled, key=lambda b: b.cy)]
        diffs = [round(b - a, 1) for a, b in zip(gaps, gaps[1:])]
        self.assertTrue(all(abs(diff - 200.0) <= 1.5 for diff in diffs), diffs)

    def test_viewport_crop_is_720p(self):
        frame = np.zeros((1080, 2416, 3), dtype=np.uint8)
        transform = ViewportTransform(x0=300, y0=0, x1=1810, y1=848, sx=1.5, sy=1.5)
        cropped = transform.crop(frame)
        self.assertEqual(cropped.shape[:2], (720, 1280))
        self.assertTrue(transform.meaningful)


class HudProbeGuardTests(unittest.TestCase):
    @staticmethod
    def _parser(transform: ViewportTransform) -> BoardVisionParser:
        parser = BoardVisionParser.__new__(BoardVisionParser)
        parser.last_viewport = transform
        parser.last_hud_probe = {}
        parser._hud_probe_cache = {}
        parser._hud_context_token = 0
        parser._frame_det_calls = 0
        parser._frame_ocr_ms = 0.0
        parser.ocr = mock.Mock(return_value=([], None))
        return parser

    @staticmethod
    def _mobile_frame_transform():
        frame = np.zeros((1080, 2416, 3), dtype=np.uint8)
        transform = ViewportTransform(
            x0=300,
            y0=0,
            x1=1810,
            y1=848,
            sx=1.5,
            sy=1.5,
            source_size=(1080, 2416),
        )
        return frame, transform

    @staticmethod
    def _hud_lines(round_digit: int = 1, sunk: str = "12,000"):
        return [
            (
                [[500, 100], [600, 100], [600, 130], [500, 130]],
                f"第{round_digit}回合",
                0.99,
            ),
            (
                [[900, 150], [1080, 150], [1080, 175], [900, 175]],
                "本局投入",
                0.99,
            ),
            (
                [[1100, 150], [1180, 150], [1180, 175], [1100, 175]],
                sunk,
                0.99,
            ),
        ]

    def test_standard_16_9_full_frame_skips_probe(self):
        for width, height in ((1920, 1080), (2560, 1440)):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            transform = ViewportTransform(
                x0=0,
                y0=0,
                x1=float(width),
                y1=float(height),
                sx=width / 1280.0,
                sy=height / 720.0,
                source_size=(height, width),
            )
            self.assertTrue(
                BoardVisionParser._is_standard_16_9_viewport(transform, frame)
            )
            parser = self._parser(transform)
            self.assertEqual(parser._probe_hud_source(frame), {})
            parser.ocr.assert_not_called()

    def test_mobile_viewport_probe_result_is_cached(self):
        frame, transform = self._mobile_frame_transform()
        self.assertFalse(BoardVisionParser._is_standard_16_9_viewport(transform, frame))
        parser = self._parser(transform)
        parser.ocr = mock.Mock(return_value=(self._hud_lines(), None))
        first = parser._probe_hud_source(frame)
        second = parser._probe_hud_source(frame)
        parser.ocr.assert_called_once()
        self.assertEqual(first, second)
        self.assertEqual(second["round_num"], 1)
        self.assertEqual(second["sunk_cost"], 12000)

    def test_hud_cache_expires_after_ttl(self):
        frame, transform = self._mobile_frame_transform()
        parser = self._parser(transform)
        parser.ocr = mock.Mock(return_value=(self._hud_lines(), None))
        with mock.patch(
            "zzz_auction.vision.time.monotonic",
            side_effect=[100.0, 100.2, 100.6],
        ):
            parser._probe_hud_source(frame)
            parser._probe_hud_source(frame)
            parser._probe_hud_source(frame)
        self.assertEqual(parser.ocr.call_count, 2)

    def test_hud_cache_invalidated_for_new_match_context(self):
        frame, transform = self._mobile_frame_transform()
        parser = self._parser(transform)
        parser.ocr = mock.Mock(return_value=(self._hud_lines(), None))
        parser._probe_hud_source(frame)
        parser.invalidate_hud_cache()
        parser._probe_hud_source(frame)
        self.assertEqual(parser.ocr.call_count, 2)
        self.assertEqual(parser._hud_context_token, 1)

    def test_round_digit_change_busts_cache_within_ttl(self):
        frame_a, transform = self._mobile_frame_transform()
        parser = self._parser(transform)
        parser.ocr = mock.Mock(
            side_effect=[(self._hud_lines(1), None), (self._hud_lines(2), None)]
        )
        first = parser._probe_hud_source(frame_a)
        entry = parser._hud_probe_cache["band"]
        roi = entry["round_roi"]
        bx0 = transform.x0 + 177.5 * transform.sx
        by0 = transform.y0 + 157.5 * transform.sy
        bx1 = transform.x0 + 718.5 * transform.sx
        band_x0 = max(0, int(bx0 - 90 * transform.sx))
        band_y0 = max(0, int(by0 - 360 * transform.sy))
        band_x1 = min(frame_a.shape[1], int(bx1 + 900 * transform.sx))
        band_y1 = min(frame_a.shape[0], int(by0 + 40 * transform.sy))
        longest = max(band_x1 - band_x0, band_y1 - band_y0)
        scale = 1600.0 / longest if longest > 1600 else 1.0
        src_x = band_x0 + int(roi[0] / scale) + 2
        src_y = band_y0 + int(roi[1] / scale) + 2
        frame_b = frame_a.copy()
        frame_b[src_y, src_x] = 255
        second = parser._probe_hud_source(frame_b)
        self.assertEqual(parser.ocr.call_count, 2)
        self.assertEqual(first["round_num"], 1)
        self.assertEqual(second["round_num"], 2)

    def test_numeric_rois_do_not_fall_back_to_detection(self):
        parser = BoardVisionParser()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        with (
            mock.patch.object(parser, "_ocr_text_nodet", return_value="18,000"),
            mock.patch.object(parser, "_ocr_text") as det,
        ):
            self.assertEqual(parser.parse_sunk_cost(frame), 18_000)
            self.assertEqual(parser.parse_countdown(frame), 18.0)
            det.assert_not_called()


class MobileViewportTests(unittest.TestCase):
    def setUp(self):
        self.parser = BoardVisionParser()
        if not self.parser.locator.available:
            self.skipTest("YOLO viewport model not available")

    def test_mobile_frames_are_not_idle(self):
        for name, expected_round in (
            ("mob_raw_t0180.jpg", 1),
            ("mob_raw_t0225.jpg", 2),
        ):
            path = MOBILE_DIR / name
            if not path.exists():
                self.skipTest(f"missing mobile frame {path}")
            image = cv2.imdecode(
                np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR
            )
            self.assertIsNotNone(image)
            transform = self.parser.locator.locate(image)
            self.assertIsNotNone(transform)
            self.assertTrue(transform.meaningful)
            screen, round_num, *_ = self.parser.detect_screen_and_header(image)
            self.assertNotEqual(screen, "idle")
            self.assertEqual(int(round_num), expected_round)


class BehaviorAccountantTests(unittest.TestCase):
    def test_sunk_jump_records_self_buy(self):
        acc = BehaviorAccountant()
        acc.observe(
            round_num=1,
            phase="线索购买",
            offers=[],
            sunk_cost=0,
            seat_characters=[None] * 4,
        )
        acc.observe(
            round_num=1,
            phase="线索购买",
            offers=[],
            sunk_cost=18_000,
            seat_characters=["miyabi", None, None, None],
        )
        types = [event.event_type for event in acc.events]
        self.assertIn("buy_clue", types)
        self.assertTrue(any(event.is_self for event in acc.events))

    def test_auction_badge_records_lock(self):
        acc = BehaviorAccountant()
        acc.observe(
            round_num=2,
            phase="线索拍卖",
            offers=[],
            sunk_cost=0,
            seat_characters=[None] * 4,
        )
        offers = [
            _offer(current_bidder_seat=3, purchased=True, locked=True, card_index=2)
        ]
        acc.observe(
            round_num=2,
            phase="线索拍卖",
            offers=offers,
            sunk_cost=0,
            seat_characters=[None] * 4,
        )
        types = [event.event_type for event in acc.events]
        self.assertIn("lock_clue", types)
        row = next(r for r in acc.behavior_rows() if r.seat == 3)
        self.assertGreaterEqual(row.known_clue_count, 1)

    def test_final_bid_jump_records_final(self):
        acc = BehaviorAccountant()
        acc.observe(
            round_num=5,
            phase="最终拍卖",
            offers=[],
            sunk_cost=100_000,
            seat_characters=[None] * 4,
        )
        acc.observe(
            round_num=5,
            phase="最终拍卖",
            offers=[],
            sunk_cost=850_000,
            seat_characters=[None] * 4,
        )
        self.assertIn("final_bid", [e.event_type for e in acc.events])

    def test_pelios_canonical_slug_consumes_free_clue(self):
        acc = BehaviorAccountant()
        acc.observe(
            round_num=1,
            phase="线索购买",
            offers=[],
            sunk_cost=0,
            seat_characters=["pelios", None, None, None],
        )
        acc.observe(
            round_num=1,
            phase="线索购买",
            offers=[],
            sunk_cost=18_000,
            seat_characters=["pelios", None, None, None],
        )
        row = acc.summaries[1]
        self.assertEqual(row.skill_counter["free_clues_total"], 3)
        self.assertEqual(row.skill_counter["free_clues_used"], 1)

    def test_severian_canonical_slug_records_auction_bonus(self):
        acc = BehaviorAccountant()
        offers = [_offer(current_bidder_seat=1, current_bid=12_000, card_index=2)]
        acc.observe(
            round_num=2,
            phase="线索拍卖",
            offers=offers,
            sunk_cost=0,
            seat_characters=["severian", None, None, None],
        )
        row = acc.summaries[1]
        self.assertEqual(row.skill_counter["auction_win_bonus_full_items"], 2)

    def test_legacy_slug_aliases_still_resolve(self):
        acc = BehaviorAccountant()
        acc.observe(
            round_num=1,
            phase="线索购买",
            offers=[],
            sunk_cost=0,
            seat_characters=["pelloy", None, None, None],
        )
        acc.observe(
            round_num=1,
            phase="线索购买",
            offers=[],
            sunk_cost=18_000,
            seat_characters=["pelloy", None, None, None],
        )
        self.assertEqual(acc.summaries[1].skill_counter["free_clues_used"], 1)

        legacy = BehaviorAccountant()
        legacy.observe(
            round_num=2,
            phase="线索拍卖",
            offers=[_offer(current_bidder_seat=1, current_bid=12_000, card_index=2)],
            sunk_cost=0,
            seat_characters=["seve", None, None, None],
        )
        self.assertEqual(
            legacy.summaries[1].skill_counter["auction_win_bonus_full_items"], 2
        )


class JevPacketTests(unittest.TestCase):
    def test_board_summary_uses_canonical_board_item_fields(self):
        state = MatchState(
            venue="fuhao",
            round_num=1,
            phase="线索购买",
            board_items=[
                BoardItem(
                    r0=0,
                    c0=0,
                    r1=1,
                    c1=1,
                    is_full_info=True,
                    est_expected=None,
                ),
                BoardItem(
                    r0=2,
                    c0=0,
                    r1=3,
                    c1=2,
                    is_full_info=True,
                    est_expected=123_456,
                ),
            ],
        )
        summary = state.to_jev_packet().board_summary
        self.assertEqual(summary["items_detected"], 2)
        self.assertEqual(summary["full_info_items"], 2)
        self.assertEqual(summary["known_value"], 123_456)
        self.assertEqual(summary["total_cells"], 4 + 6)

    def test_seat_characters_fixed_order(self):
        state = MatchState(
            venue="fuhao",
            round_num=2,
            phase="线索拍卖",
            players=[
                PlayerSlot(seat=3, character_slug="vivian"),
                PlayerSlot(seat=1, character_slug="miyabi", is_self=True),
                PlayerSlot(seat=4, character_slug="fioni"),
            ],
        )
        packet = state.to_jev_packet()
        self.assertEqual(packet.seat_characters, ["miyabi", None, "vivian", "fioni"])
        self.assertEqual(len(packet.seat_characters), 4)

    def test_events_survive_roundtrip(self):
        state = MatchState(venue="xingui", round_num=3, phase="线索拍卖")
        packet = state.to_jev_packet()
        payload = packet.model_dump()
        rebuilt = type(packet)(**payload)
        self.assertEqual(rebuilt.seat_characters, [None, None, None, None])


class SimulatorTests(unittest.TestCase):
    def _engine(self, seed: int = 5):
        from research.sim_selfplay import SimConfig, SimMatchEngine

        engine = SimMatchEngine(config=SimConfig(venue="xingui", seed=seed, rollouts=2))
        packet = engine.reset(SimConfig(venue="xingui", seed=seed, rollouts=2))
        return engine, packet

    def test_reset_packet_contract(self):
        _engine, packet = self._engine()
        self.assertEqual(len(packet.seat_characters), 4)
        self.assertEqual(packet.venue, "xingui")
        self.assertGreater(packet.ref_max, packet.ref_min)
        self.assertEqual(len(packet.players_behavior), 4)
        self.assertTrue(packet.clue_offers)

    def test_step_advances_to_final(self):
        engine, packet = self._engine()
        for _ in range(20):
            if engine.rt.done:
                break
            packet, done, _info = engine.step(engine._heuristic_action())
        self.assertTrue(engine.rt.done)
        self.assertIn("self_net", engine.rt.info)

    def test_counterfactual_covers_all_actions(self):
        engine, packet = self._engine()
        engine.step({"type": "pass"})  # buy -> auction
        packet = engine._packet()
        actions = [
            {"type": "pass"},
            {"type": "bid_step", "card_index": 1, "amount": 6000},
            {"type": "snipe"},
        ]
        result = engine.eval_counterfactual(packet, actions, rollouts=2)
        kinds = [row["action"]["type"] for row in result["candidates"]]
        self.assertEqual(set(kinds), {"pass", "bid_step", "snipe"})
        for row in result["candidates"]:
            self.assertGreaterEqual(int(row["score_bucket"]), 0)
            self.assertLessEqual(int(row["score_bucket"]), 9)
        self.assertGreaterEqual(float(result["noul_pos_prob"]), 0.0)
        self.assertLessEqual(float(result["noul_pos_prob"]), 1.0)


if __name__ == "__main__":
    unittest.main()
