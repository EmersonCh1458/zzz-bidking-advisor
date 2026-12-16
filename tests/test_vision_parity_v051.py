"""Track A vision-parity fixes for v0.5.1 (synthetic 720p frames only)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from zzz_auction.models import ClueOffer, MatchState, PlayerSlot
from zzz_auction.ocr_parsers import load_roi_config
from zzz_auction.vision import BoardVisionParser, MatchStateTracker


def _frame(value: int = 0) -> np.ndarray:
    return np.full((720, 1280, 3), value, dtype=np.uint8)


def _bare_parser() -> BoardVisionParser:
    """Parser with only the state needed by the pure-vision helpers."""
    parser = BoardVisionParser.__new__(BoardVisionParser)
    parser.roi = load_roi_config()
    parser._patch_cache = {}
    parser._f720_src = None
    parser._f720_out = None
    return parser


class FrameChangedTests(unittest.TestCase):
    def test_small_right_panel_price_update_triggers(self) -> None:
        tracker = MatchStateTracker(parser=object())  # type: ignore[arg-type]
        base = np.full((720, 1280, 3), 30, dtype=np.uint8)
        self.assertTrue(tracker._frame_changed(base))
        self.assertFalse(tracker._frame_changed(base.copy()))

        changed = base.copy()
        # One card's price strip only: far too small for the whole-board thumb.
        changed[255:295, 900:960] = 255
        self.assertTrue(tracker._frame_changed(changed))

    def test_left_status_badge_change_triggers(self) -> None:
        tracker = MatchStateTracker(parser=object())  # type: ignore[arg-type]
        base = np.full((720, 1280, 3), 30, dtype=np.uint8)
        self.assertTrue(tracker._frame_changed(base))
        self.assertFalse(tracker._frame_changed(base.copy()))

        changed = base.copy()
        # Left rail snipe bell lit on the player status badge.
        changed[100:145, 115:147] = 255
        self.assertTrue(tracker._frame_changed(changed))

    def test_reset_clears_sub_thumb_caches(self) -> None:
        parser = SimpleNamespace(reset_parser_caches=lambda: None)
        tracker = MatchStateTracker(parser=parser)  # type: ignore[arg-type]
        tracker._frame_changed(_frame())
        self.assertIsNotNone(tracker._last_right_thumb)
        self.assertIsNotNone(tracker._last_status_thumb)
        tracker.reset()
        self.assertIsNone(tracker._last_right_thumb)
        self.assertIsNone(tracker._last_status_thumb)


class CardStarTests(unittest.TestCase):
    @staticmethod
    def _hsv(hue: int, sat: int = 200, val: int = 200) -> np.ndarray:
        hsv = np.zeros((200, 200, 3), dtype=np.uint8)
        hsv[:, :, 0] = hue
        hsv[:, :, 1] = sat
        hsv[:, :, 2] = val
        return hsv

    def test_star_tiers(self) -> None:
        roi = (0, 0, 150, 150)
        cases = {0: 6, 170: 6, 25: 5, 145: 4, 110: 3, 70: 2}
        for hue, expected in cases.items():
            with self.subTest(hue=hue):
                self.assertEqual(
                    BoardVisionParser._card_star_from_icon(self._hsv(hue), roi),
                    expected,
                )
        grey = self._hsv(0, sat=0, val=200)
        self.assertEqual(BoardVisionParser._card_star_from_icon(grey, roi), 1)

    def test_dark_icon_has_no_star(self) -> None:
        dark = np.zeros((200, 200, 3), dtype=np.uint8)
        self.assertIsNone(
            BoardVisionParser._card_star_from_icon(dark, (0, 0, 150, 150))
        )


class BuyCardTests(unittest.TestCase):
    CARD = (775, 165, 1185, 295)

    def test_green_checkmark_marks_purchased(self) -> None:
        frame = _frame()
        x0, y0, x1, y1 = self.CARD
        frame[y0 + 60 : y0 + 110, x1 - 65 : x1 - 15] = (0, 255, 0)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        self.assertTrue(BoardVisionParser._buy_card_purchased(hsv, self.CARD))

    def test_no_checkmark_is_not_purchased(self) -> None:
        hsv = cv2.cvtColor(_frame(), cv2.COLOR_BGR2HSV)
        self.assertFalse(BoardVisionParser._buy_card_purchased(hsv, self.CARD))

    def _parse_buy_card(self, price_text: str) -> ClueOffer:
        parser = _bare_parser()

        def line_bands(gray, x0, y0, x1, y1, *args, **kwargs):
            return [(y0 + 5, y0 + 25, 0)]

        def card_ocr(frame_bgr, roi, scale=1.0):
            return "测试线索" if roi[1] < 300 else ""

        with (
            patch.object(parser, "parse_phase", return_value="线索购买"),
            patch.object(parser, "_cached_patch", return_value=(False, None)),
            patch.object(parser, "_line_bands", side_effect=line_bands),
            patch.object(parser, "_ocr_text_nodet", side_effect=card_ocr),
            patch.object(parser, "_ocr_text_cached", return_value=price_text),
        ):
            offers = parser.parse_round_offers(_frame(), "buy")
        self.assertEqual(len(offers), 1)
        return offers[0]

    def test_at_cap_text_is_not_purchased(self) -> None:
        offer = self._parse_buy_card("已达上限")
        self.assertFalse(offer.purchased)
        self.assertFalse(offer.locked)

    def test_sold_text_marks_purchased(self) -> None:
        offer = self._parse_buy_card("已售出")
        self.assertTrue(offer.purchased)


class LeaderBadgeTests(unittest.TestCase):
    CARD = (775, 165, 1185, 295)

    def test_leader_circle_hsv_seats(self) -> None:
        hsv = np.zeros((720, 1280, 3), dtype=np.uint8)
        x0, y0, _, _ = self.CARD
        for hue, seat in ((0, 1), (30, 2), (145, 3), (110, 4)):
            with self.subTest(seat=seat):
                hsv[:] = 0
                hsv[y0 + 58 : y0 + 94, x0 + 118 : x0 + 162] = (hue, 255, 255)
                self.assertEqual(
                    BoardVisionParser._leader_seat_from_badge(hsv, self.CARD), seat
                )

    def test_no_saturated_badge_returns_none(self) -> None:
        hsv = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertIsNone(BoardVisionParser._leader_seat_from_badge(hsv, self.CARD))

    def test_hsv_badge_reads_middle_bid(self) -> None:
        parser = _bare_parser()
        frame = _frame()
        x0, y0, _, _ = self.CARD
        frame[y0 + 58 : y0 + 94, x0 + 118 : x0 + 162] = (0, 0, 255)  # red -> 1P
        calls = []

        def fake_ocr(frame_bgr, roi, scale=1.0):
            calls.append(roi)
            return "12,000"

        parser._ocr_text_nodet = fake_ocr  # type: ignore[method-assign]
        offer = ClueOffer(card_index=1, offer_type="auction")
        parser._fill_leader_seats(frame, [self.CARD], [offer])
        self.assertEqual(offer.current_bidder_seat, 1)
        self.assertEqual(offer.leader, "1P")
        self.assertEqual(offer.current_bid, 12_000)
        self.assertGreaterEqual(offer.high_bid, 12_000)
        self.assertIn((925, 225, 1030, 257), calls)

    def test_text_fallback_still_reads_seat(self) -> None:
        parser = _bare_parser()
        parser._ocr_text_nodet = (  # type: ignore[method-assign]
            lambda frame_bgr, roi, scale=1.0: "3P 领先"
        )
        offer = ClueOffer(card_index=1, offer_type="auction")
        parser._fill_leader_seats(_frame(), [self.CARD], [offer])
        self.assertEqual(offer.current_bidder_seat, 3)
        self.assertEqual(offer.leader, "3P")


class SnipeSeatTests(unittest.TestCase):
    SEAT_Y = {1: (95, 145), 2: (208, 258), 3: (322, 372), 4: (436, 486)}

    def _frame_with_bell(self, seat: int, color=(0, 255, 255)) -> np.ndarray:
        frame = _frame()
        y0, y1 = self.SEAT_Y[seat]
        frame[y0:y1, 112:148] = color
        return frame

    def test_detects_yellow_bell_r2_to_r4(self) -> None:
        parser = _bare_parser()
        for seat in (2, 3, 4):
            with self.subTest(seat=seat):
                frame = self._frame_with_bell(seat)
                self.assertEqual(parser.parse_snipe_seat(frame, seat, "线索购买"), seat)

    def test_ignores_round_one_and_other_phases(self) -> None:
        parser = _bare_parser()
        frame = self._frame_with_bell(2)
        self.assertIsNone(parser.parse_snipe_seat(frame, 1, "线索购买"))
        self.assertIsNone(parser.parse_snipe_seat(frame, 2, "线索拍卖"))

    def test_green_checkmark_is_not_a_bell(self) -> None:
        parser = _bare_parser()
        frame = self._frame_with_bell(3, color=(0, 255, 0))
        self.assertIsNone(parser.parse_snipe_seat(frame, 3, "线索购买"))


class EarlyBidCostTests(unittest.TestCase):
    def test_raw_ocr_text_with_thousand_separator(self) -> None:
        parser = _bare_parser()
        parser._ocr_text_nodet = (  # type: ignore[method-assign]
            lambda frame_bgr, roi, scale=1.0: "150.000"
        )
        self.assertEqual(parser.parse_early_bid_cost(_frame()), 150_000)

    def test_visible_zero_returns_zero(self) -> None:
        parser = _bare_parser()
        parser._ocr_text_nodet = (  # type: ignore[method-assign]
            lambda frame_bgr, roi, scale=1.0: "0"
        )
        self.assertEqual(parser.parse_early_bid_cost(_frame()), 0)

    def test_glyph_mask_recovers_when_raw_ocr_is_garbled(self) -> None:
        parser = _bare_parser()
        parser._frame_det_calls = 0
        parser._frame_ocr_ms = 0.0
        frame = _frame(0)
        x0, y0, x1, y1 = parser.roi["rois"]["economy"]["early_bid_cost"]
        # Coloured coin should be filtered out; white digit survives the mask.
        frame[y0 + 4 : y0 + 26, x0 + 2 : x0 + 28] = (255, 120, 0)
        frame[y0 + 14 : y0 + 28, x0 + 44 : x0 + 56] = (240, 240, 240)
        seen = {}

        def fake_ocr(canvas):
            seen["shape"] = canvas.shape
            box = [[0, 0], [10, 10], [100, 100], [10, 100], [0, 0]]
            return ([[box, "0", 0.91]], None)

        parser.ocr = fake_ocr  # type: ignore[method-assign]
        parser._ocr_text_nodet = (  # type: ignore[method-assign]
            lambda frame_bgr, roi, scale=1.0: "?乱"
        )
        self.assertEqual(parser.parse_early_bid_cost(frame), 0)
        self.assertEqual(parser._frame_det_calls, 1)
        self.assertGreater(seen["shape"][0], y1 - y0)

    def test_blank_region_returns_none_without_fallback_ocr(self) -> None:
        parser = _bare_parser()
        parser._frame_det_calls = 0
        parser._frame_ocr_ms = 0.0
        parser._ocr_text_nodet = (  # type: ignore[method-assign]
            lambda frame_bgr, roi, scale=1.0: ""
        )

        def fail_ocr(canvas):
            raise AssertionError("mask OCR must not run for a blank ROI")

        parser.ocr = fail_ocr  # type: ignore[method-assign]
        self.assertIsNone(parser.parse_early_bid_cost(_frame(0)))


class TraitBadgeTests(unittest.TestCase):
    @staticmethod
    def _profile(slug: str, name: str, short: str, skill: str, faction: str):
        return SimpleNamespace(
            slug=slug,
            name=name,
            short_name=short,
            skill_name=skill,
            faction=faction,
            archetype="控场",
            threat_level="high",
        )

    def _parser(self) -> BoardVisionParser:
        parser = _bare_parser()
        parser.characters = {  # type: ignore[assignment]
            "alpha": self._profile("alpha", "测试角色", "测试", "特质甲", "独有阵营"),
            "beta": self._profile("beta", "二号角色", "二号", "共享特质", "共享阵营"),
            "gamma": self._profile("gamma", "三号角色", "三号", "共享特质", "共享阵营"),
        }
        return parser

    def test_parse_badge_reads_configured_roi(self) -> None:
        parser = _bare_parser()
        captured = {}

        def fake_cached(key, frame_bgr, roi, **kwargs):
            captured["key"] = key
            captured["roi"] = tuple(roi)
            captured["kwargs"] = kwargs
            return "  特质甲  "

        parser._ocr_text_cached = fake_cached  # type: ignore[method-assign]
        self.assertEqual(parser.parse_p1_trait_badge(_frame()), "特质甲")
        self.assertEqual(captured["roi"], (12, 170, 115, 198))
        self.assertEqual(captured["key"], "p1.trait_badge")
        self.assertFalse(captured["kwargs"].get("allow_det_fallback", True))

    def test_resolver_requires_unique_longest_match(self) -> None:
        parser = self._parser()
        self.assertEqual(
            parser._resolve_trait_badge_character("特质甲触发").slug, "alpha"
        )
        self.assertIsNone(parser._resolve_trait_badge_character("共享特质"))
        self.assertIsNone(
            parser._resolve_trait_badge_character("特质甲", allowed_slugs={"beta"})
        )
        self.assertIsNone(parser._resolve_trait_badge_character(""))

    def test_fill_slot_only_applies_to_unresolved_seat(self) -> None:
        parser = self._parser()
        seat1 = PlayerSlot(
            seat=1, character_slug=None, warnings=["头像置信度不足，角色待确认"]
        )
        profile = parser._fill_slot_from_trait_badge(
            seat1, "特质甲", allowed_slugs={"alpha", "beta"}
        )
        self.assertIsNotNone(profile)
        assert profile is not None
        self.assertEqual(seat1.character_slug, "alpha")
        self.assertEqual(seat1.trait_badge, "特质甲")
        self.assertIn("1P 特质角标兜底识别", seat1.warnings)
        self.assertNotIn("头像置信度不足，角色待确认", seat1.warnings)

        resolved = PlayerSlot(seat=1, character_slug="beta", trait_badge="")
        self.assertIsNone(parser._fill_slot_from_trait_badge(resolved, "特质甲"))
        self.assertEqual(resolved.character_slug, "beta")
        self.assertEqual(resolved.trait_badge, "")

    def test_match_players_uses_badge_only_as_fallback(self) -> None:
        parser = self._parser()
        frame = np.random.default_rng(0).integers(
            0, 255, size=(720, 1280, 3), dtype=np.uint8
        )
        fallback_slots = [
            PlayerSlot(seat=1, character_slug=None),
            PlayerSlot(
                seat=2,
                character_slug="beta",
                character_name="二号角色",
                threat_level="high",
                avatar_score=0.92,
            ),
        ]
        with (
            patch("zzz_auction.vision.match_player_crops", return_value=fallback_slots),
            patch.object(parser, "parse_p1_trait_badge", return_value="特质甲"),
        ):
            players = parser.match_players(frame, prefer_left=True)
        seat1 = next(player for player in players if player.seat == 1)
        self.assertEqual(seat1.character_slug, "alpha")
        self.assertEqual(seat1.trait_badge, "特质甲")
        self.assertTrue(any("特质角标" in warning for warning in seat1.warnings))

        confirmed_slots = [
            PlayerSlot(
                seat=1,
                character_slug="beta",
                character_name="二号角色",
                threat_level="high",
                avatar_score=0.92,
            ),
            PlayerSlot(
                seat=2,
                character_slug="alpha",
                character_name="测试角色",
                threat_level="high",
                avatar_score=0.92,
            ),
        ]
        with (
            patch(
                "zzz_auction.vision.match_player_crops", return_value=confirmed_slots
            ),
            patch.object(
                parser,
                "parse_p1_trait_badge",
                side_effect=AssertionError("badge must not run when seat1 resolved"),
            ),
        ):
            players = parser.match_players(frame, prefer_left=True)
        seat1 = next(player for player in players if player.seat == 1)
        self.assertEqual(seat1.character_slug, "beta")

    def test_match_state_new_fields_default_and_serialize(self) -> None:
        state = MatchState()
        self.assertIsNone(state.early_bid_cost)
        self.assertEqual(state.p1_trait_badge, "")
        self.assertEqual(PlayerSlot(seat=1).trait_badge, "")
        state.early_bid_cost = 150_000
        state.p1_trait_badge = "特质甲"
        dumped = state.model_dump()
        self.assertEqual(dumped["early_bid_cost"], 150_000)
        self.assertEqual(dumped["p1_trait_badge"], "特质甲")


class SyncBehaviorTests(unittest.TestCase):
    def test_forwards_new_optional_fields(self) -> None:
        tracker = MatchStateTracker(parser=object())  # type: ignore[arg-type]
        tracker.state = MatchState(round_num=2, venue="xingui", phase="线索购买")
        captured = {}

        class _Accountant:
            events = []
            behavior = []

            def observe(self, **kwargs):
                captured.update(kwargs)
                return []

            def behavior_rows(self):
                return []

        tracker.accountant = _Accountant()  # type: ignore[assignment]
        tracker._sync_behavior("线索购买", [], snipe_seat=4)
        self.assertEqual(captured["snipe_seat"], 4)
        self.assertEqual(captured["venue"], "xingui")
        self.assertIn("final_bid_state", captured)


if __name__ == "__main__":
    unittest.main()
