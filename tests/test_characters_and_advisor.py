from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from zzz_auction.advisor import (
    advise_clue_auction,
    advise_clue_buy,
    advise_final_bid,
    build_advice,
    build_final_advice,
    build_settlement_record,
    maybe_commentary,
    record_settlement,
    snipe_decision_label,
)
from zzz_auction.catalog import CollectibleCatalog
from zzz_auction.hero_skills import free_clue_budget, skill_for, SLUG_ALIASES
from zzz_auction.characters import (
    derive_constraints,
    get_character,
    load_character_avatar_variants,
    load_character_avatars,
    load_characters,
    match_player_crops,
    self_character,
    self_player,
)
from zzz_auction.config import DEFAULT_CONFIG
from zzz_auction.models import (
    AggregateClues,
    BidRanking,
    BoardItem,
    ClueOffer,
    DebriefGroundTruth,
    FinalBidState,
    ItemEstimate,
    MatchEvent,
    MatchState,
    PlayerBehaviorSummary,
    PlayerSlot,
    PredictionResult,
    StatRow,
)
from zzz_auction.overlay import HudController
from zzz_auction.server import AppEngine
from zzz_auction.policy import (
    SnipeDecision,
    clue_lock_opportunity_cost,
    clue_max_wtp,
    clue_pool_information_factor,
    compare_continue_vs_abandon,
    dividend,
    expected_dividend,
    incremental_win_value,
    infer_opponent_info,
    load_venue_economics,
    plan_final_bid,
    should_snipe,
    summarize_outline_risk,
    winner_total_cost,
)
from zzz_auction.predictor import AuctionPredictor, _feasible_shapes_for_dashed
from zzz_auction.vision import (
    GRID_XS,
    GRID_YS,
    BoardVisionParser,
    DebriefStabilizer,
    _imread_unicode,
    _parse_signed_value,
    count_debrief_qualities,
    infer_venue_from_offers,
    load_roi_config,
    match_player_crops as vision_match_player_crops,
    outline_kind,
    parse_debrief_texts,
    parse_final_bid_texts,
    parse_offer_text,
    parse_venue_text,
)


def make_prediction(
    total: float = 2_000_000, p25: float = 1_500_000, p50: float = 2_000_000
) -> PredictionResult:
    return PredictionResult(
        expected_total=total,
        median_total=p50,
        p10=total * 0.6,
        p25=p25,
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


def make_outline_items() -> list[BoardItem]:
    return [
        BoardItem(
            r0=0,
            c0=0,
            r1=0,
            c1=0,
            has_outline=False,
            outline_kind="dashed",
            quality=4,
            category_id=3,
        ),
        BoardItem(
            r0=0,
            c0=4,
            r1=0,
            c1=4,
            has_outline=False,
            outline_kind="dashed",
            quality=5,
            category_id=5,
        ),
        BoardItem(
            r0=4,
            c0=0,
            r1=6,
            c1=2,
            has_outline=True,
            outline_kind="grey",
            quality=None,
            category_id=None,
        ),
    ]


def make_outline_estimates() -> list[ItemEstimate]:
    large_shapes = [(1, 1), (2, 3), (3, 2), (3, 4), (4, 3)]
    return [
        ItemEstimate(
            r0=0,
            c0=0,
            r1=0,
            c1=0,
            has_outline=False,
            quality=4,
            category_id=3,
            candidate_count=5,
            min_value=100_000,
            max_value=900_000,
            mean_value=400_000,
            sample_names=[],
            allowed_shapes=large_shapes,
        ),
        ItemEstimate(
            r0=0,
            c0=4,
            r1=0,
            c1=4,
            has_outline=False,
            quality=5,
            category_id=5,
            candidate_count=5,
            min_value=200_000,
            max_value=1_500_000,
            mean_value=700_000,
            sample_names=[],
            allowed_shapes=large_shapes,
        ),
        ItemEstimate(
            r0=4,
            c0=0,
            r1=6,
            c1=2,
            has_outline=True,
            quality=None,
            category_id=None,
            candidate_count=3,
            min_value=100_000,
            max_value=1_900_000,
            mean_value=800_000,
            sample_names=[],
            allowed_shapes=[(3, 3)],
        ),
    ]


def make_outline_prediction(
    total: float = 2_000_000, unknown_cells: int = 40
) -> PredictionResult:
    return make_prediction(total=total).model_copy(
        update={
            "unknown_cells": unknown_cells,
            "item_estimates": make_outline_estimates(),
        }
    )


def make_outline_state(
    round_num: int = 2, slug: str = "kafka", **kwargs: object
) -> MatchState:
    return MatchState(
        round_num=round_num,
        phase="线索购买",
        players=[PlayerSlot(seat=1, character_slug=slug, is_self=True)],
        board_items=make_outline_items(),
        **kwargs,
    )


class ModelContractTests(unittest.TestCase):
    def test_new_state_fields_and_outline_defaults(self) -> None:
        state = MatchState()
        self.assertEqual(state.venue, "fuhao")
        self.assertEqual(state.players, [])
        self.assertEqual(state.sunk_cost, 0)
        self.assertEqual(state.round_offers, [])
        self.assertIsNone(state.final_bid_state)
        self.assertEqual(BoardItem(r0=0, c0=0, r1=0, c1=0).outline_kind, "grey")

    def test_player_and_final_bid_models(self) -> None:
        player = PlayerSlot(
            seat=3,
            character_slug="yeshunguang",
            character_name="叶瞬光",
            threat_level="high",
        )
        offer = ClueOffer(
            card_index=1, offer_type="auction", quality=4, category_id=3, shape=(1, 2)
        )
        final = FinalBidState(
            rankings=[BidRanking(rank=1, player="1P", bid=500_000, is_self=True)],
            my_bid=500_000,
            remaining_bids=3,
            min_bid=750_000,
            step_options=[250_000, 500_000],
            is_leading=True,
        )
        state = MatchState(
            players=[player],
            round_offers=[offer],
            final_bid_state=final,
            sunk_cost=100_000,
        )
        self.assertEqual(state.players[0].seat, 3)
        self.assertEqual(state.round_offers[0].shape, (1, 2))
        self.assertEqual(state.final_bid_state.remaining_bids, 3)


class CharacterConstraintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profiles = load_characters()

    def test_loads_all_twelve(self) -> None:
        self.assertEqual(len(self.profiles), 12)
        self.assertEqual(get_character("miyabi", self.profiles).name, "星见雅")
        self.assertEqual(get_character("叶瞬光", self.profiles).slug, "yeshunguang")

    def test_archetypes_and_round_dynamic_threat_tiers(self) -> None:
        valid_threats = {"low", "medium", "high", "very_high"}
        for profile in self.profiles.values():
            self.assertTrue(profile.archetype)
            self.assertIn(profile.threat_level, valid_threats)
            self.assertIn(profile.snipe_risk, valid_threats)

        self.assertEqual(self.profiles["fioni"].threat_level, "very_high")
        self.assertEqual(self.profiles["fioni"].snipe_risk, "very_high")
        self.assertEqual(self.profiles["kafka"].threat_level, "high")
        self.assertEqual(self.profiles["kafka"].snipe_risk, "high")
        self.assertEqual(self.profiles["severian"].threat_level, "high")
        self.assertEqual(self.profiles["yeshunguang"].threat_level, "medium")
        self.assertEqual(self.profiles["nangongyu"].threat_level, "low")

        self.assertEqual(self.profiles["nicole"].effective_threat(1), "low")
        self.assertEqual(self.profiles["nicole"].effective_threat(4), "medium")
        self.assertEqual(self.profiles["miyabi"].effective_threat(1), "medium")
        self.assertEqual(self.profiles["miyabi"].effective_threat(2), "medium")
        self.assertEqual(self.profiles["miyabi"].effective_threat(3), "high")
        self.assertEqual(self.profiles["lemier"].effective_threat(1), "low")
        self.assertEqual(self.profiles["lemier"].effective_threat(3), "low")
        self.assertEqual(self.profiles["lemier"].effective_threat(4), "high")
        self.assertEqual(self.profiles["ellen"].effective_threat(1), "medium")
        self.assertEqual(self.profiles["ellen"].effective_threat(3), "medium")
        self.assertEqual(self.profiles["ellen"].effective_threat(4), "high")

    def test_miyabi_cumulative_quality_exhaustion(self) -> None:
        miyabi = self.profiles["miyabi"]
        self.assertEqual(derive_constraints(miyabi, 1).exhausted_qualities, {1})
        self.assertEqual(derive_constraints(miyabi, 2).exhausted_qualities, {1, 2})
        self.assertEqual(derive_constraints(miyabi, 3).exhausted_qualities, {1, 2, 3})
        self.assertEqual(derive_constraints(miyabi, 4).exhausted_qualities, {1, 2, 3})

    def test_nangongyu_grey_whitelist_and_unknown_exclusion(self) -> None:
        c = derive_constraints(self.profiles["nangongyu"], 1)
        self.assertEqual(c.grey_allowed_categories, {3, 5})
        self.assertEqual(c.unknown_excluded_categories, {3, 5})
        # 灰框允许 3/5 并不等于全局排空 3/5
        self.assertNotIn(3, c.exhausted_categories)
        self.assertNotIn(5, c.exhausted_categories)

    def test_ellen_category_five_exhausted_from_round_two(self) -> None:
        ellen = self.profiles["ellen"]
        self.assertNotIn(5, derive_constraints(ellen, 1).exhausted_categories)
        self.assertIn(5, derive_constraints(ellen, 2).exhausted_categories)

    def test_character_clue_text_extraction(self) -> None:
        kafka = derive_constraints(
            self.profiles["kafka"], 1, ["盲盒内 Z 级藏品共有 3 件"]
        )
        self.assertEqual(kafka.known_quality_count.get(5), 3)
        ysg = derive_constraints(
            self.profiles["yeshunguang"], 1, ["本回合不会出现珠宝饰品类藏品"]
        )
        self.assertIn(3, ysg.exhausted_categories)
        self.assertTrue(ysg.notes)

    def test_duplicate_characters_are_allowed_per_slot(self) -> None:
        avatars = {
            "yeshunguang": _imread_unicode(
                Path("data/characters/10_yeshunguang.png"), 1
            ),
            "fioni": _imread_unicode(Path("data/characters/11_fioni.png"), 1),
            "wanzhou": _imread_unicode(Path("data/characters/01_wanzhou.png"), 1),
        }
        for slug, img in avatars.items():
            self.assertIsNotNone(img, slug)
        crops = [
            avatars["yeshunguang"],
            avatars["fioni"],
            avatars["yeshunguang"],
            avatars["wanzhou"],
        ]
        players = vision_match_player_crops(crops)
        self.assertEqual(
            [p.character_slug for p in players],
            ["yeshunguang", "fioni", "yeshunguang", "wanzhou"],
        )
        self.assertEqual([p.seat for p in players], [1, 2, 3, 4])
        self.assertTrue(players[0].is_self)
        self.assertFalse(players[2].is_self)

    def test_allowed_slugs_restricts_rematch_to_match_roster(self) -> None:
        # A later left-column rematch must not invent a character that never
        # appeared on the confirmation screen.  In the raw footage the 2P crop
        # can look like Severian even though the roster only contains Miyabi.
        avatars = {
            "yeshunguang": _imread_unicode(
                Path("data/characters/10_yeshunguang.png"), 1
            ),
            "fioni": _imread_unicode(Path("data/characters/11_fioni.png"), 1),
            "wanzhou": _imread_unicode(Path("data/characters/01_wanzhou.png"), 1),
        }
        crops = [
            avatars["yeshunguang"],
            avatars["fioni"],
            avatars["yeshunguang"],
            avatars["wanzhou"],
        ]
        players = vision_match_player_crops(
            crops, allowed_slugs=["yeshunguang", "wanzhou"]
        )
        slugs = [p.character_slug for p in players]
        self.assertNotIn("fioni", slugs)
        self.assertTrue(all(slug in {None, "yeshunguang", "wanzhou"} for slug in slugs))

    def test_zoomed_portrait_crop_matches_same_character(self) -> None:
        # The in-game circular avatar is a zoomed crop of the portrait.  The
        # multiscale probe must recover that identity without relaxing the
        # fail-safe threshold used by vision.match_players.
        image = _imread_unicode(Path("data/characters/08_ellen.png"), 1)
        self.assertIsNotNone(image)
        height, width = image.shape[:2]
        margin = int(min(height, width) * 0.18)
        zoomed = image[margin : height - margin, margin : width - margin]
        zoomed = cv2.resize(zoomed, (80, 80))
        players = vision_match_player_crops([zoomed], threshold=0.85, margin=0.06)
        self.assertEqual(players[0].character_slug, "ellen")

    def test_self_player_and_character_helpers(self) -> None:
        p1 = PlayerSlot(seat=1, character_slug="miyabi", is_self=False)
        p3 = PlayerSlot(seat=3, character_slug="yeshunguang", is_self=True)
        state = MatchState(players=[p1, p3])
        self.assertEqual(self_player(state).seat, 3)
        self.assertEqual(self_character(state, self.profiles).slug, "yeshunguang")


class ThreeLayerConstraintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = CollectibleCatalog()
        cls.predictor = AuctionPredictor(cls.catalog, seed=7)

    def test_solid_shapes_are_not_rotated(self) -> None:
        horizontal = BoardItem(r0=0, c0=0, r1=0, c1=1, has_outline=True)
        vertical = BoardItem(r0=0, c0=0, r1=1, c1=0, has_outline=True)
        self.assertEqual((horizontal.rows, horizontal.cols), (1, 2))
        self.assertEqual((vertical.rows, vertical.cols), (2, 1))
        state = MatchState(in_auction=True, board_items=[horizontal])
        est = self.predictor.predict(state, n_sim=24).item_estimates[0]
        self.assertEqual(
            est.candidate_count, len(self.catalog.filter_candidates(shape=(1, 2)))
        )
        state = MatchState(in_auction=True, board_items=[vertical])
        est = self.predictor.predict(state, n_sim=24).item_estimates[0]
        self.assertEqual(
            est.candidate_count, len(self.catalog.filter_candidates(shape=(2, 1)))
        )

    def test_solid_one_by_one_is_locked_to_one_cell(self) -> None:
        item = BoardItem(r0=3, c0=4, r1=3, c1=4, has_outline=True, quality=3)
        state = MatchState(in_auction=True, board_items=[item])
        est = self.predictor.predict(state, n_sim=24).item_estimates[0]
        self.assertEqual(est.allowed_shapes, [(1, 1)])

    def test_dashed_anchor_keeps_one_by_one_possibility(self) -> None:
        item = BoardItem(r0=0, c0=0, r1=0, c1=0, has_outline=False, quality=3)
        state = MatchState(in_auction=True, board_items=[item])
        est = self.predictor.predict(state, n_sim=24).item_estimates[0]
        self.assertIn((1, 1), est.allowed_shapes)
        self.assertGreater(len(est.allowed_shapes), 1)

    def test_dashed_excludes_one_by_one_only_when_size_one_is_exhausted(self) -> None:
        item = BoardItem(r0=0, c0=0, r1=0, c1=0, has_outline=False, quality=3)
        clues = AggregateClues(by_cell_size={1: StatRow(count=0, total_cells=0)})
        state = MatchState(in_auction=True, board_items=[item], clues=clues)
        est = self.predictor.predict(state, n_sim=24).item_estimates[0]
        self.assertNotIn((1, 1), est.allowed_shapes)

    def test_multicell_dashed_border_profile_detects_dashes(self) -> None:
        parser = object.__new__(BoardVisionParser)
        hsv = np.zeros((720, 1280, 3), dtype=np.uint8)
        x0, x1 = int(round(GRID_XS[3])), int(round(GRID_XS[6]))
        y0, y1 = int(round(GRID_YS[2])), int(round(GRID_YS[4]))
        for i, x in enumerate(range(x0 + 6, x1 - 6)):
            if (i // 6) % 2 == 0:
                hsv[y0 + 1 : y0 + 4, x, 2] = 200
                hsv[y1 - 3 : y1, x, 2] = 200
        for i, y in enumerate(range(y0 + 6, y1 - 6)):
            if (i // 6) % 2 == 0:
                hsv[y, x0 + 1 : x0 + 4, 2] = 200
                hsv[y, x1 - 3 : x1, 2] = 200
        self.assertTrue(parser._is_dashed_border(hsv, 2, 3, 3, 5))

        solid = np.zeros_like(hsv)
        solid[y0 + 1 : y0 + 4, x0 + 6 : x1 - 6, 2] = 200
        solid[y1 - 3 : y1, x0 + 6 : x1 - 6, 2] = 200
        solid[y0 + 6 : y1 - 6, x0 + 1 : x0 + 4, 2] = 200
        solid[y0 + 6 : y1 - 6, x1 - 3 : x1, 2] = 200
        self.assertFalse(parser._is_dashed_border(solid, 2, 3, 3, 5))

    def test_multicell_dashed_component_collapses_to_anchor(self) -> None:
        parser = object.__new__(BoardVisionParser)
        parser._classify_cell_color = lambda hsv, r, c: (
            ("q", 2) if 2 <= r <= 3 and 3 <= c <= 5 else ("empty", None)
        )
        parser._is_dashed_single_cell = lambda *args: False
        parser._is_dashed_border = lambda *args: True
        parser._has_separating_trench = lambda *args, **kwargs: False
        parser._classify_item_border_quality = lambda *args: 2
        parser._item_border_stats = lambda *args: (100.0, 200.0)
        parser._match_category_icon = lambda *args: None
        parser._match_full_sprite = lambda *args: None

        items = parser.parse_board(np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual((item.r0, item.c0, item.r1, item.c1), (2, 3, 2, 3))
        self.assertFalse(item.has_outline)
        self.assertEqual(item.outline_kind, "dashed")
        self.assertEqual(item.quality, 2)

    def test_two_dimensional_collision_pruning(self) -> None:
        mask = np.zeros((10, 12), dtype=bool)
        mask[0:2, 2:4] = True
        shapes = _feasible_shapes_for_dashed(0, 0, mask, self.catalog.all_shapes)
        self.assertNotIn((1, 3), shapes)
        self.assertNotIn((2, 3), shapes)
        self.assertIn((1, 2), shapes)
        shapes_no_one = _feasible_shapes_for_dashed(
            0, 0, mask, self.catalog.all_shapes, exclude_one_cell=True
        )
        self.assertNotIn((1, 1), shapes_no_one)

    def test_outline_kind_semantics(self) -> None:
        self.assertEqual(
            outline_kind(
                True, None, dashed=False, border_saturation=10, border_value=180
            ),
            "white",
        )
        self.assertEqual(
            outline_kind(
                True, None, dashed=False, border_saturation=10, border_value=90
            ),
            "grey",
        )
        self.assertEqual(
            outline_kind(
                True, 4, dashed=False, border_saturation=120, border_value=200
            ),
            "colored",
        )
        self.assertEqual(
            outline_kind(
                False, 3, dashed=True, border_saturation=120, border_value=200
            ),
            "dashed",
        )


class PolicyTests(unittest.TestCase):
    def test_dividend_formula(self) -> None:
        self.assertEqual(dividend(10_000_000, 6_000_000), 1_000_000)
        self.assertEqual(dividend(1_000_000, 2_000_000), 0)
        self.assertEqual(
            winner_total_cost(1_000_000, 200_000, 300_000, 500_000), 2_000_000
        )

    def test_early_clue_pool_and_public_star_inference(self) -> None:
        self.assertGreater(
            clue_pool_information_factor(1), clue_pool_information_factor(4)
        )
        intel = infer_opponent_info(
            [PlayerSlot(seat=2, character_slug="wanzhou")], round_num=1
        )
        self.assertTrue(any("4★+" in warning for warning in intel[0].warnings))

    def test_clue_wtp_pays_for_lock_opportunity_cost(self) -> None:
        pred = make_prediction(total=2_000_000)
        base = clue_max_wtp(pred, 500_000, expected_uplift=300_000, rounds_left=1)
        locked = clue_max_wtp(pred, 500_000, expected_uplift=300_000, rounds_left=4)
        self.assertLess(locked, base)
        self.assertGreater(
            clue_lock_opportunity_cost(500_000, 300_000, 4),
            clue_lock_opportunity_cost(500_000, 300_000, 1),
        )

    def test_incremental_compare_ignores_sunk_cost(self) -> None:
        # 继续加价：E[V - target] = 1.5M，大于放弃分红 0.3M。
        should_win, _ = compare_continue_vs_abandon([2_000_000], 500_000, 300_000)
        self.assertTrue(should_win)
        # 即使把 3M 沉没成本计入总账会亏损，也不应影响增量判断。
        self.assertEqual(incremental_win_value([2_000_000], 500_000), 1_500_000)
        should_abandon, detail = compare_continue_vs_abandon(
            [1_000_000], 800_000, 300_000
        )
        self.assertFalse(should_abandon)
        self.assertEqual(detail["continue_ev"], 200_000)

    def test_final_bid_five_bid_quota_and_steps(self) -> None:
        econ = load_venue_economics("xingui")
        pred = make_prediction(total=2_000_000)
        state = MatchState(
            venue="xingui",
            sunk_cost=300_000,
            final_bid_state=FinalBidState(
                my_bid=250_000,
                min_bid=600_000,
                remaining_bids=0,
                max_bids=5,
                step_options=[-250_000, 250_000, 1_000_000],
            ),
        )
        plan = plan_final_bid(pred, state, econ)
        self.assertEqual(plan.action, "abandon")
        self.assertEqual(plan.remaining_bids, 0)

        state.final_bid_state.remaining_bids = 5
        plan = plan_final_bid(pred, state, econ)
        self.assertEqual(plan.remaining_bids, 5)
        self.assertGreaterEqual(plan.target_bid, 600_000)
        self.assertEqual(plan.target_bid % 250_000, 0)

    def test_snipe_only_round_two_to_four_and_once_globally(self) -> None:
        econ = load_venue_economics("fuhao")
        early = should_snipe(1, econ, 2_000_000, "very_high", already_sniped=False)
        self.assertFalse(early.should_snipe)
        d2 = should_snipe(2, econ, 2_000_000, "very_high", already_sniped=False)
        self.assertTrue(d2.should_snipe)
        self.assertGreater(d2.success_probability, 0.3)
        used = should_snipe(3, econ, 2_000_000, "very_high", already_sniped=True)
        self.assertFalse(used.should_snipe)

    def test_plan_final_bid_prefers_venue_steps_over_ocr_noise(self) -> None:
        # OCR on the tiny +/- buttons occasionally yields values like 100.
        # The venue table is authoritative, so the plan must stay on its grid.
        econ = load_venue_economics("xingui")
        pred = make_prediction(total=2_000_000)
        state = MatchState(
            venue="xingui",
            final_bid_state=FinalBidState(
                my_bid=1_250_000,
                min_bid=250_000,
                remaining_bids=5,
                step_options=[-2_500_000, 250_000, 100],
            ),
        )
        plan = plan_final_bid(pred, state, econ)
        self.assertEqual(plan.target_bid % 250_000, 0)
        self.assertGreaterEqual(plan.target_bid, 1_250_000)


class OutlineDecisionTests(unittest.TestCase):
    def test_outline_summary_detects_dashed_and_grey_uncertainty(self) -> None:
        state = make_outline_state()
        prediction = make_outline_prediction()
        risk = summarize_outline_risk(state, prediction)
        self.assertEqual(risk.dashed_count, 2)
        self.assertGreater(risk.dashed_size_variance, 0)
        self.assertEqual(risk.dashed_high_star_ambiguous, 2)
        self.assertEqual(risk.grey_big_count, 1)
        self.assertGreaterEqual(risk.risk_score, 0.45)
        self.assertTrue(risk.big12_potential)
        self.assertTrue(any("大轮廓灰框" in note for note in risk.notes))
        self.assertTrue(any("高星虚线" in note for note in risk.notes))

    def test_outline_clue_eig_uses_unknown_cells_without_anchors(self) -> None:
        state = MatchState(
            round_num=1,
            phase="线索购买",
            players=[PlayerSlot(seat=1, character_slug="kafka", is_self=True)],
        )
        prediction = make_prediction().model_copy(update={"unknown_cells": 50})
        outline = ClueOffer(
            card_index=1,
            offer_type="buy",
            quality=4,
            category_id=3,
            price=6000,
            text="随机显示3件藏品的轮廓",
        )
        plain = ClueOffer(
            card_index=2,
            offer_type="buy",
            quality=4,
            category_id=3,
            price=6000,
            text="显示某品质藏品数量",
        )
        result = advise_clue_buy(state, prediction, [outline, plain])
        rows = {row["card_index"]: row for row in result["offers"]}
        self.assertGreater(rows[1]["outline_eig"], 0)
        self.assertTrue(any("未显露约 50 格" in note for note in rows[1]["notes"]))
        self.assertGreater(rows[1]["expected_gain"], rows[2]["expected_gain"])

    def test_outline_risk_buffer_only_near_chase_boundary(self) -> None:
        prediction = make_outline_prediction()
        risk = summarize_outline_risk(make_outline_state(), prediction)
        xingui = load_venue_economics("xingui")

        moderate = make_outline_state(
            round_num=4,
            venue="xingui",
            final_bid_state=FinalBidState(
                my_bid=1_400_000,
                min_bid=250_000,
                remaining_bids=5,
                step_options=[250_000],
            ),
        )
        moderate_plan = plan_final_bid(prediction, moderate, xingui, outline_risk=risk)
        self.assertNotIn("轮廓风险缓冲", moderate_plan.reason)

        aggressive = make_outline_state(
            round_num=4,
            venue="xingui",
            final_bid_state=FinalBidState(
                my_bid=1_850_000,
                min_bid=250_000,
                remaining_bids=5,
                step_options=[250_000],
            ),
        )
        aggressive_plan = plan_final_bid(
            prediction, aggressive, xingui, outline_risk=risk
        )
        self.assertIn("轮廓风险缓冲", aggressive_plan.reason)

    def test_snipe_and_final_bid_are_outline_risk_aware(self) -> None:
        state = make_outline_state()
        prediction = make_outline_prediction()
        risk = summarize_outline_risk(state, prediction)
        econ = load_venue_economics("fuhao")
        baseline = should_snipe(2, econ, 2_000_000, "very_high")
        cautious = should_snipe(2, econ, 2_000_000, "very_high", outline_risk=risk)
        self.assertLess(cautious.success_probability, baseline.success_probability)
        self.assertIn("轮廓风险", cautious.reason)

        final_state = make_outline_state(
            round_num=4,
            venue="xingui",
            final_bid_state=FinalBidState(
                my_bid=1_600_000,
                min_bid=250_000,
                remaining_bids=5,
                max_bids=5,
                step_options=[250_000],
                is_leading=False,
            ),
        )
        xingui = load_venue_economics("xingui")
        plan = plan_final_bid(prediction, final_state, xingui, outline_risk=risk)
        self.assertAlmostEqual(
            plan.expected_dividend,
            expected_dividend(prediction, plan.all_in_cost),
            places=4,
        )
        self.assertIn("轮廓", plan.reason)

        advice = build_advice(final_state, prediction, xingui)
        self.assertIn("outline_risk", advice)
        self.assertTrue(any("轮廓" in alert for alert in advice["alerts"]))
        self.assertIn("轮廓", advice["final_bid"]["reason"])

        fast = build_final_advice(final_state, prediction, xingui)
        self.assertIn("outline_risk", fast)
        self.assertTrue(any("轮廓" in alert for alert in fast["alerts"]))

    def test_outline_clue_eig_boost_and_stat_row_exclusion(self) -> None:
        state = make_outline_state()
        prediction = make_outline_prediction()
        offers = [
            ClueOffer(
                card_index=1,
                offer_type="buy",
                quality=4,
                category_id=3,
                price=6000,
                text="随机显示3件藏品的轮廓",
            ),
            ClueOffer(
                card_index=2,
                offer_type="buy",
                quality=4,
                category_id=3,
                price=6000,
                text="显示某品质藏品数量",
            ),
            ClueOffer(
                card_index=3,
                offer_type="buy",
                quality=4,
                category_id=3,
                price=6000,
                text="总占格恰好为12格",
            ),
        ]
        result = advise_clue_buy(state, prediction, offers)
        self.assertEqual(result["card_index"], 1)
        rows = {row["card_index"]: row for row in result["offers"]}
        self.assertTrue(rows[1]["outline_reveal"])
        self.assertGreater(rows[1]["expected_gain"], rows[2]["expected_gain"])
        self.assertFalse(rows[3]["outline_reveal"])
        self.assertEqual(rows[3]["outline_eig"], 0)

    def test_outline_auction_uplift_and_reason(self) -> None:
        state = make_outline_state()
        prediction = make_outline_prediction()
        outline = ClueOffer(
            card_index=1,
            offer_type="auction",
            quality=4,
            category_id=3,
            price=10_000,
            current_bid=10_000,
            text="显示某品质全部藏品的轮廓",
        )
        baseline = ClueOffer(
            card_index=2,
            offer_type="auction",
            quality=4,
            category_id=3,
            price=10_000,
            current_bid=10_000,
            text="显示某品质藏品数量",
        )
        boosted = advise_clue_auction(state, prediction, outline)
        plain = advise_clue_auction(state, prediction, baseline)
        self.assertGreater(boosted["outline_eig"], 0)
        self.assertTrue(boosted["outline_reveal"])
        self.assertIn("轮廓", boosted["reason"])
        self.assertGreater(boosted["expected_uplift"], plain["expected_uplift"])

    def test_character_outline_dedup_for_miyabi_nicole_nangongyu(self) -> None:
        cases = [
            ("miyabi", 2, 2, 3, "星见雅"),
            ("nicole", 3, 4, 3, "妮可"),
            ("nangongyu", 1, 4, 3, "南宫羽"),
        ]
        for slug, round_num, quality, category_id, keyword in cases:
            with self.subTest(slug=slug):
                offer = ClueOffer(
                    card_index=1,
                    offer_type="buy",
                    quality=quality,
                    category_id=category_id,
                    price=6000,
                    text="随机显示3件藏品的轮廓",
                )
                state = make_outline_state(round_num=round_num, slug=slug)
                baseline_state = make_outline_state(round_num=round_num, slug="kafka")
                result = advise_clue_buy(state, make_outline_prediction(), [offer])
                baseline = advise_clue_buy(
                    baseline_state, make_outline_prediction(), [offer]
                )
                row = result["offers"][0]
                self.assertIn(keyword, " ".join(row["notes"]))
                self.assertLess(
                    row["outline_eig"], baseline["offers"][0]["outline_eig"]
                )

    def test_build_advice_evaluates_all_auction_cards(self) -> None:
        state = make_outline_state()
        state.round_offers = [
            ClueOffer(
                card_index=1,
                offer_type="auction",
                quality=5,
                category_id=5,
                price=10_000,
                current_bid=10_000,
                locked=True,
                text="随机显示3件藏品的轮廓",
            ),
            ClueOffer(
                card_index=2,
                offer_type="auction",
                quality=4,
                category_id=3,
                price=10_000,
                current_bid=10_000,
                locked=False,
                text="随机显示3件藏品的轮廓",
            ),
        ]
        advice = build_advice(state, make_outline_prediction())
        self.assertEqual(advice["clue_auction"]["card_index"], 2)
        self.assertNotEqual(advice["clue_auction"]["action"], "locked")
        self.assertEqual(len(advice["clue_auction"]["candidates"]), 2)
        encoded = json.dumps(advice, ensure_ascii=False)
        self.assertIn("candidates", encoded)


class AdvisorTests(unittest.TestCase):
    def test_advice_contract_and_offline_commentary(self) -> None:
        state = MatchState(
            in_auction=True,
            round_num=2,
            phase="线索购买",
            venue="fuhao",
            players=[
                PlayerSlot(
                    seat=1,
                    character_slug="miyabi",
                    character_name="星见雅",
                    is_self=True,
                )
            ],
            round_offers=[
                ClueOffer(
                    card_index=1, offer_type="buy", quality=4, category_id=3, price=6000
                ),
                ClueOffer(
                    card_index=2, offer_type="buy", quality=1, category_id=1, price=6000
                ),
            ],
        )
        advice = build_advice(state, make_prediction())
        for key in (
            "venue",
            "players",
            "phase_banner",
            "clue_buy",
            "clue_auction",
            "final_bid",
        ):
            self.assertIn(key, advice)
        self.assertTrue(advice["players"])
        self.assertTrue(advice["clue_buy"]["offers"])
        self.assertEqual(advice["clue_buy"]["action"], "buy")

        called = []
        os.environ.pop("ZZZ_ADVISOR_COMMENTARY", None)
        maybe_commentary(advice, lambda text: called.append(text))
        time.sleep(0.05)
        self.assertEqual(called, [])

    def test_settlement_state_returns_wait_advice(self) -> None:
        state = MatchState(
            screen_type="debrief",
            round_num=5,
            phase="结算",
            venue="fuhao",
            players=[PlayerSlot(seat=1, character_slug="wanzhou", is_self=True)],
            debrief=DebriefGroundTruth(
                outcome="lost",
                box_value=1_403_350,
                winner_cost=2_316_400,
                winner_profit=-913_050,
            ),
        )
        advice = build_advice(state, make_prediction())
        self.assertEqual(advice["final_bid"]["action"], "wait")
        self.assertIn("结算", advice["final_bid"]["instruction"])
        self.assertEqual(advice["clue_buy"]["action"], "wait")
        self.assertEqual(advice["clue_auction"]["action"], "wait")
        self.assertIsNone(advice["snipe"])

    def test_kafka_snipe_lemier_cutoff_and_final_threat_escalation(self) -> None:
        r2_state = MatchState(
            in_auction=True,
            round_num=2,
            phase="线索购买",
            venue="fuhao",
            players=[
                PlayerSlot(seat=1, character_slug="wanzhou", is_self=True),
                PlayerSlot(seat=2, character_slug="kafka"),
                PlayerSlot(seat=3, character_slug="yeshunguang"),
                PlayerSlot(seat=4, character_slug="nangongyu"),
            ],
        )
        r2_advice = build_advice(
            r2_state, make_prediction(total=3_000_000, p50=3_000_000)
        )
        self.assertTrue(any("卡芙卡" in msg for msg in r2_advice["alerts"]))
        self.assertIsNotNone(r2_advice["snipe"])
        self.assertIn("high", r2_advice["snipe"]["reason"])
        by_seat = {row["seat"]: row for row in r2_advice["players"]}
        self.assertEqual(by_seat[2]["archetype"], "快攻抢拍")
        self.assertEqual(by_seat[2]["threat_level"], "high")
        self.assertEqual(by_seat[3]["threat_level"], "medium")
        self.assertEqual(by_seat[4]["threat_level"], "low")

        r3_state = MatchState(
            in_auction=True,
            round_num=3,
            phase="线索购买",
            venue="fuhao",
            players=[
                PlayerSlot(seat=1, character_slug="wanzhou", is_self=True),
                PlayerSlot(seat=2, character_slug="lemier"),
            ],
        )
        r3_advice = build_advice(
            r3_state, make_prediction(total=3_000_000, p50=3_000_000)
        )
        self.assertTrue(
            any("蕾米埃尔" in msg and "截断" in msg for msg in r3_advice["alerts"])
        )

        r5_state = MatchState(
            in_auction=True,
            round_num=5,
            phase="出价阶段",
            venue="fuhao",
            players=[
                PlayerSlot(seat=1, character_slug="wanzhou", is_self=True),
                PlayerSlot(seat=2, character_slug="lemier"),
                PlayerSlot(seat=3, character_slug="miyabi"),
            ],
            final_bid_state=FinalBidState(
                my_bid=1_000_000, remaining_bids=4, min_bid=1_250_000
            ),
        )
        r5_advice = build_final_advice(
            r5_state, make_prediction(total=3_000_000, p50=3_000_000)
        )
        r5_by_seat = {row["seat"]: row for row in r5_advice["players"]}
        self.assertEqual(r5_by_seat[2]["threat_level"], "high")
        self.assertEqual(r5_by_seat[3]["threat_level"], "high")

    def test_wanzhou_filters_low_star_personal_clues(self) -> None:
        state = MatchState(
            in_auction=True,
            round_num=1,
            phase="线索购买",
            players=[PlayerSlot(seat=1, character_slug="wanzhou", is_self=True)],
            round_offers=[
                ClueOffer(card_index=1, offer_type="buy", quality=2, price=6000),
                ClueOffer(card_index=2, offer_type="buy", quality=4, price=6000),
            ],
        )
        result = advise_clue_buy(state, make_prediction(), state.round_offers)
        self.assertEqual(result["card_index"], 2)
        self.assertIn("4", result["reason"])

    def test_final_bid_instruction_and_settlement_jsonl(self) -> None:
        state = MatchState(
            venue="xingui",
            sunk_cost=300_000,
            final_bid_state=FinalBidState(
                my_bid=250_000, min_bid=250_000, remaining_bids=5, is_leading=False
            ),
        )
        res = advise_final_bid(state, make_prediction(), state.final_bid_state)
        self.assertIn(res["action"], ("raise", "hold", "abandon"))
        self.assertTrue(res["instruction"])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settlements.jsonl"
            record_settlement(path, {"match_id": "t1", "net": 123})
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(rows[0]["net"], 123)


class VisionContractTests(unittest.TestCase):
    def test_roi_and_venue_parsing(self) -> None:
        cfg = load_roi_config()
        self.assertEqual(cfg["board_grid"]["cols"], 12)
        self.assertEqual(parse_venue_text("富豪场"), "fuhao")
        self.assertEqual(parse_venue_text("新贵场"), "xingui")
        self.assertEqual(parse_venue_text("大众场"), "dazhong")

    def test_offer_text_parsing(self) -> None:
        offer = parse_offer_text(
            "拍卖 · S级 · 珠宝饰品 · 2×1 · 当前最高价 120万",
            card_index=2,
            offer_type="auction",
        )
        self.assertEqual(offer.card_index, 2)
        self.assertEqual(offer.offer_type, "auction")
        self.assertEqual(offer.quality, 4)
        self.assertEqual(offer.category_id, 3)
        self.assertEqual(offer.shape, (1, 2))
        self.assertEqual(offer.current_bid, 1_200_000)

    def test_venue_inferred_from_clue_price_without_capsule(self) -> None:
        offers = [
            ClueOffer(card_index=1, offer_type="buy", price=3000),
            ClueOffer(card_index=2, offer_type="buy", price=3000),
            ClueOffer(card_index=3, offer_type="buy", price=0),
        ]
        self.assertEqual(infer_venue_from_offers(offers), "xingui")
        offers = [ClueOffer(card_index=1, offer_type="buy", price=6000)]
        self.assertEqual(infer_venue_from_offers(offers), "fuhao")
        offers = [
            ClueOffer(card_index=1, offer_type="buy", price=3000),
            ClueOffer(card_index=2, offer_type="buy", price=6000),
        ]
        self.assertIsNone(infer_venue_from_offers(offers))

    def test_auction_card_anti_snipe_timer_and_lock(self) -> None:
        offer = parse_offer_text(
            "拍卖 · A级 · 工业物资 · 当前最高价 80万 · 领先者 2P · 防狙击 5秒 · 已锁定",
            card_index=1,
            offer_type="auction",
        )
        self.assertEqual(offer.timer_sec, 5.0)
        self.assertTrue(offer.locked)
        self.assertEqual(offer.leader, "2P")
        self.assertFalse(offer.can_bid)

    def test_final_bid_text_parsing_clamps_quota(self) -> None:
        final = parse_final_bid_texts(
            rank_texts=["1st 我 2,000,000", "2nd 2P 1,500,000"],
            bid_texts=[2_000_000, 1_500_000],
            my_bid_text="1,750,000",
            remaining_text="剩余出价次数 7/5",
            min_bid_text="最低加价 250,000",
            step_options=[250_000, 1_000_000],
        )
        self.assertEqual(final.remaining_bids, 5)
        self.assertEqual(final.my_bid, 1_750_000)
        self.assertEqual(final.rankings[0].bid, 2_000_000)
        self.assertTrue(final.is_leading)
        self.assertEqual(final.min_bid, 250_000)

    def test_offer_model_keeps_auction_lock(self) -> None:
        offer = ClueOffer(
            card_index=1, offer_type="auction", locked=True, current_bid=500_000
        )
        self.assertFalse(offer.can_bid)

    def test_final_panel_ocr_cache_skips_repeated_columns(self) -> None:
        parser = BoardVisionParser()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        badge_calls = {"n": 0}
        bid_calls = {"n": 0}

        def fake_ocr_roi(_frame, x0, _y0, _x1, _y1):
            badge_calls["n"] += 1
            return [
                (1170, 194, "4P", 0.99),
                (1170, 265, "我", 0.99),
                (1170, 336, "2P", 0.99),
                (1170, 407, "3P", 0.99),
            ]

        def fake_nodet(_frame, box):
            x0, y0, _x1, y1 = box
            if 1020 <= x0 < 1140 and 160 <= y0 < 425:
                bid_calls["n"] += 1
                return "1,000,000" if y0 < 220 else "0"
            if x0 == 1140:
                return {175: "4P", 240: "我", 305: "2P", 370: "3P"}.get(y0, "")
            if x0 == 840 and y0 == 450:
                return "1,000,000"
            if x0 == 895:
                return "可出价次数：5"
            return ""

        with (
            mock.patch.object(parser, "_ocr_roi", side_effect=fake_ocr_roi),
            mock.patch.object(parser, "_ocr_text_nodet", side_effect=fake_nodet),
            mock.patch.object(parser, "_ocr_text", return_value=""),
        ):
            first = parser.parse_final_bid_state(
                frame, phase="出价阶段", venue="xingui", timer_text="13"
            )
            first_badge = badge_calls["n"]
            first_bid = bid_calls["n"]
            second = parser.parse_final_bid_state(
                frame, phase="出价阶段", venue="xingui", timer_text="12"
            )
        # Badges are read with detection-free per-row OCR now, so the legacy
        # detector column must never be called.
        self.assertEqual(first_badge, 0)
        self.assertEqual(first_bid, 4)
        self.assertEqual(badge_calls["n"], first_badge)
        self.assertEqual(bid_calls["n"], first_bid)
        self.assertEqual(second.rank_bid_values[0], 1_000_000)
        # 1P's panel keeps the amount of the previous leader.  An OCR'd
        # my_bid equal to the top row must NOT relabel that opponent as 1P.
        self.assertFalse(second.rankings[0].is_self)
        self.assertEqual(second.rankings[0].player, "4P")
        self.assertTrue(second.rankings[0].player_verified)

    def test_final_panel_gate_rejects_non_final_screen(self) -> None:
        parser = BoardVisionParser()
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        panel = blank.copy()
        panel[180:330, 1030:1190] = 255
        self.assertFalse(parser._looks_like_final_panel(blank))
        self.assertTrue(parser._looks_like_final_panel(panel))


class DebriefGroundTruthTests(unittest.TestCase):
    def _gt(self, **kwargs) -> DebriefGroundTruth:
        payload = dict(
            outcome="won",
            winner_name="EmilaCiallo",
            box_value=100,
            winner_cost=40,
            winner_profit=60,
        )
        payload.update(kwargs)
        return DebriefGroundTruth(**payload)

    def test_model_defaults_and_match_state_compatibility(self) -> None:
        gt = DebriefGroundTruth(outcome="lost")
        self.assertEqual(gt.winner_name, "")
        self.assertEqual(gt.box_value, 0)
        self.assertEqual(gt.player_pnls, {})
        self.assertFalse(gt.is_complete)
        self.assertIsNone(MatchState().debrief)

    def test_won_text_infers_winner_seat_and_full_pnls(self) -> None:
        gt = parse_debrief_texts(
            "BID WON 满载而归",
            "EmilaCiallo",
            "2,544,900",
            "1,308,600",
            "+1,236,300",
            ["2P -50,000 3P -50,000 4P -211,200"],
        )
        self.assertIsNotNone(gt)
        assert gt is not None
        self.assertEqual(gt.outcome, "won")
        self.assertEqual(gt.box_value, 2_544_900)
        self.assertEqual(gt.winner_cost, 1_308_600)
        self.assertEqual(gt.winner_profit, 1_236_300)
        self.assertEqual(
            gt.player_pnls,
            {"1P": 1_236_300, "2P": -50_000, "3P": -50_000, "4P": -211_200},
        )

    def test_lost_text_handles_negative_profit(self) -> None:
        gt = parse_debrief_texts(
            "BID LOST 失之交臂",
            "Nao",
            "1,403,350",
            "2,316,400",
            "-913,050",
            ["1P +156,462", "3P +155,862", "4P +155,262"],
        )
        self.assertIsNotNone(gt)
        assert gt is not None
        self.assertEqual(gt.outcome, "lost")
        self.assertEqual(gt.winner_profit, -913_050)
        self.assertEqual(gt.player_pnls["2P"], -913_050)
        self.assertEqual(gt.player_pnls["1P"], 156_462)

    def test_chinese_title_and_signed_variants(self) -> None:
        self.assertEqual(_parse_signed_value("−913,050"), -913_050)
        self.assertEqual(_parse_signed_value("- 913,050"), -913_050)
        self.assertEqual(_parse_signed_value("亏损 913,050"), -913_050)
        gt = parse_debrief_texts(
            "满载而归",
            "A",
            "100",
            "40",
            "+60",
            ["1P 亏损 10", "2P -20", "4P +30"],
        )
        self.assertIsNotNone(gt)
        assert gt is not None
        self.assertEqual(gt.outcome, "won")
        self.assertEqual(gt.player_pnls["3P"], 60)

    def test_stabilizer_requires_stable_frames_and_consistency(self) -> None:
        stabilizer = DebriefStabilizer()
        gt = self._gt(player_pnls={})
        self.assertFalse(stabilizer.update(gt).is_complete)
        self.assertFalse(stabilizer.update(self._gt(player_pnls={})).is_complete)
        third = stabilizer.update(self._gt(player_pnls={}))
        self.assertTrue(third.is_complete)

        zero = self._gt(box_value=0, winner_cost=0, winner_profit=0)
        stabilizer.reset()
        self.assertFalse(stabilizer.update(zero).is_complete)
        self.assertFalse(stabilizer.update(zero).is_complete)
        self.assertFalse(stabilizer.update(zero).is_complete)

        inconsistent = self._gt(winner_profit=61)
        stabilizer.reset()
        for _ in range(3):
            self.assertFalse(stabilizer.update(inconsistent).is_complete)

    def test_stabilizer_accepts_three_bottom_seats_and_latches(self) -> None:
        stabilizer = DebriefStabilizer()
        gt = self._gt(
            player_pnls={"1P": 10, "2P": 20, "3P": 30, "4P": 60},
        )
        first = stabilizer.update(gt)
        self.assertTrue(first.is_complete)
        changed = self._gt(box_value=999, winner_cost=1, winner_profit=998)
        latched = stabilizer.update(changed)
        self.assertEqual(latched.box_value, 100)
        self.assertTrue(latched.is_complete)
        stabilizer.reset()
        self.assertFalse(stabilizer.update(self._gt(player_pnls={})).is_complete)

    def test_synthetic_debrief_grid_counts_items(self) -> None:
        cfg = load_roi_config()
        roi = tuple(cfg["rois"]["debrief"]["board_grid"])
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x0, y0, x1, y1 = roi
        cw = (x1 - x0) / 12.0
        ch = (y1 - y0) / 10.0
        colors = {
            1: (74, 96, 110),
            2: (110, 149, 160),
            3: (138, 132, 185),
            4: (22, 170, 180),
            5: (3, 215, 180),
        }

        def bgr(q: int):
            hsv = np.uint8([[[*colors[q]]]])
            return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])

        def fill(r0: int, c0: int, r1: int, c1: int, quality: int) -> None:
            xa = int(round(x0 + c0 * cw)) + 3
            xb = int(round(x0 + (c1 + 1) * cw)) - 3
            ya = int(round(y0 + r0 * ch)) + 3
            yb = int(round(y0 + (r1 + 1) * ch)) - 3
            frame[ya:yb, xa:xb] = bgr(quality)

        fill(0, 0, 0, 0, 1)
        fill(0, 2, 0, 2, 1)
        fill(0, 4, 1, 5, 2)
        fill(3, 0, 5, 1, 3)
        fill(7, 7, 7, 8, 4)
        fill(8, 10, 9, 10, 5)

        counts = count_debrief_qualities(frame, roi)
        self.assertEqual(counts, {1: 2, 2: 1, 3: 1, 4: 1, 5: 1})

    def test_real_debrief_fixture_counts_all_qualities(self) -> None:
        fixture = Path(__file__).resolve().parent / "fixtures" / "debrief_t366.png"
        if not fixture.exists():
            self.skipTest(f"missing debrief fixture: {fixture}")
        frame = _imread_unicode(fixture, cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        roi = tuple(load_roi_config()["rois"]["debrief"]["board_grid"])
        counts = count_debrief_qualities(frame, roi)
        self.assertTrue(counts, "real debrief frame must not collapse to empty counts")
        self.assertEqual(set(counts), {1, 2, 3, 4, 5})
        # The 2026-12-08 playtest frame settles at 37 items.  A few cell seams
        # sit near the split threshold, so keep a tolerance window here; the
        # synthetic grid test above is the strict regression anchor.
        total = sum(counts.values())
        self.assertGreaterEqual(total, 32)
        self.assertLessEqual(total, 42)

    def test_stabilizer_accumulates_quality_counts_per_quality_max(self) -> None:
        stabilizer = DebriefStabilizer()
        stabilizer.update(self._gt(quality_counts={1: 12}))
        second = stabilizer.update(self._gt(quality_counts={1: 12, 2: 5}))
        self.assertFalse(second.is_complete)
        latched = stabilizer.update(self._gt(quality_counts={1: 12, 2: 5, 3: 7}))
        self.assertTrue(latched.is_complete)
        self.assertEqual(latched.quality_counts, {1: 12, 2: 5, 3: 7})
        # A later, noisier frame can never shrink an already observed count.
        noisier = stabilizer.update(self._gt(quality_counts={1: 11, 2: 4, 3: 6}))
        self.assertEqual(noisier.quality_counts, {1: 12, 2: 5, 3: 7})
        served = stabilizer.update(None)
        self.assertIsNotNone(served)
        assert served is not None
        self.assertTrue(served.is_complete)
        self.assertEqual(served.quality_counts, {1: 12, 2: 5, 3: 7})

    def test_update_with_none_serves_latched_frame(self) -> None:
        stabilizer = DebriefStabilizer()
        self.assertIsNone(stabilizer.update(None))
        stabilizer.update(
            self._gt(player_pnls={"1P": 10, "2P": 20, "3P": 30, "4P": 60})
        )
        served = stabilizer.update(None)
        self.assertIsNotNone(served)
        assert served is not None
        self.assertTrue(served.is_complete)

    def test_stabilizer_marks_low_confidence_when_count_mismatches(self) -> None:
        pnls = {"1P": 10, "2P": 20, "3P": 30, "4P": 60}
        stabilizer = DebriefStabilizer()
        low = stabilizer.update(
            self._gt(quality_counts={1: 12}, player_pnls=pnls), expected_total=40
        )
        self.assertIsNotNone(low)
        assert low is not None
        self.assertEqual(low.quality_counts_confidence, "low")
        stabilizer.reset()
        high = stabilizer.update(
            self._gt(quality_counts={1: 12}, player_pnls=pnls), expected_total=12
        )
        self.assertIsNotNone(high)
        assert high is not None
        self.assertEqual(high.quality_counts_confidence, "high")

    def test_quality_counts_confidence_round_trip(self) -> None:
        gt = parse_debrief_texts(
            "BID LOST 失之交臂",
            "Nao",
            "1,403,350",
            "2,316,400",
            "-913,050",
            ["1P +156,462", "3P +155,862", "4P +155,262"],
            quality_counts={1: 12, 2: 5},
            quality_counts_confidence="low",
        )
        self.assertIsNotNone(gt)
        assert gt is not None
        self.assertEqual(gt.quality_counts, {1: 12, 2: 5})
        self.assertEqual(gt.quality_counts_confidence, "low")
        default = parse_debrief_texts(
            "满载而归", "A", "100", "40", "+60", ["1P -10", "2P -20", "4P +30"]
        )
        self.assertIsNotNone(default)
        assert default is not None
        self.assertEqual(default.quality_counts_confidence, "")

    def test_tracker_keeps_checking_debrief_after_auction_ends(self) -> None:
        from zzz_auction.vision import MatchStateTracker

        parser = mock.Mock()
        parser._last_ref_patch = None
        parser._last_ref_vals = (None, None)
        parser._final_static_cache = {}
        parser._final_bid_cache = {}
        parser._final_badge_cache = {}
        parser.detect_screen_and_header.return_value = (
            "debrief",
            0,
            "结算",
            None,
            None,
        )
        gt = self._gt(is_complete=True)
        parser.parse_debrief_ground_truth.return_value = gt
        tracker = MatchStateTracker(parser)
        tracker.state.in_auction = True
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        tracker.update(frame)
        self.assertEqual(tracker.state.screen_type, "debrief")
        self.assertIsNotNone(tracker.state.debrief)
        tracker.update(frame)
        calls = parser.detect_screen_and_header.call_args_list
        self.assertTrue(calls[0].kwargs["check_debrief"])
        self.assertTrue(calls[1].kwargs["check_debrief"])


class TrajectoryAndSettlementTests(unittest.TestCase):
    def _engine(self):
        engine = AppEngine.__new__(AppEngine)
        engine._run_id = "run-test"
        engine._init_tracking_state()
        engine._compute_lock = threading.Lock()
        engine._snapshot_lock = threading.Lock()
        engine._state_snapshot = {}
        engine._pred_snapshot = None
        engine._advice_snapshot = {}
        engine.last_prediction = None
        engine._build_advice = lambda state, pred, fast_final=False: {}
        return engine

    def _matching(self) -> MatchState:
        return MatchState(
            screen_type="matching_confirm",
            phase="匹配确认",
            venue="xingui",
            players=[PlayerSlot(seat=1, character_slug="wanzhou", is_self=True)],
        )

    def _round(self, round_num: int = 1, phase: str = "线索购买") -> MatchState:
        return MatchState(
            in_auction=True,
            screen_type="board",
            round_num=round_num,
            phase=phase,
            venue="xingui",
        )

    def _debrief(self) -> MatchState:
        return MatchState(
            screen_type="debrief",
            round_num=5,
            phase="结算",
            venue="xingui",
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

    def test_trajectory_dedupes_and_resets_on_new_match(self) -> None:
        engine = self._engine()
        matching = self._matching()
        engine._track_trajectory(matching, None, {})
        first_id = engine._match_id
        self.assertEqual(len(engine._match_trajectory), 1)
        engine._track_trajectory(matching, None, {})
        self.assertEqual(len(engine._match_trajectory), 1)

        r1 = self._round()
        engine._track_trajectory(r1, make_prediction(), {"clue_buy": {"action": "buy"}})
        self.assertEqual(engine._match_id, first_id)
        self.assertEqual(len(engine._match_trajectory), 2)
        engine._track_trajectory(r1, make_prediction(), {"clue_buy": {"action": "buy"}})
        self.assertEqual(len(engine._match_trajectory), 2)
        r2 = self._round(2)
        engine._track_trajectory(
            r2, make_prediction(), {"clue_buy": {"action": "pass"}}
        )
        self.assertEqual(len(engine._match_trajectory), 3)

        engine._track_trajectory(self._matching(), None, {})
        self.assertNotEqual(engine._match_id, first_id)
        self.assertEqual(len(engine._match_trajectory), 1)

        fresh = self._engine()
        fresh._track_trajectory(self._round(), None, {})
        self.assertEqual(len(fresh._match_trajectory), 1)
        debrief_id = fresh._match_id
        fresh._track_trajectory(self._debrief(), None, {})
        fresh._track_trajectory(self._round(2), None, {})
        self.assertNotEqual(fresh._match_id, debrief_id)

    def test_settlement_jsonl_has_trajectory_truth_and_metrics(self) -> None:
        engine = self._engine()
        pred = make_prediction(total=2_500_000)
        advice = {
            "final_bid": {
                "action": "hold",
                "instruction": "保持",
                "target_bid": 2_500_000,
            }
        }
        debrief_pred = make_prediction(total=2_600_000)
        debrief_advice = {
            "phase_banner": "结算",
            "final_bid": {"action": "wait", "instruction": "等待结算"},
        }
        # 结算记录里的建议必须由结算状态重建（结算横幅），
        # 而不是沿用最终拍卖阶段缓存的加价建议。
        engine._build_advice = lambda state, pred, fast_final=False: debrief_advice
        final_state = MatchState(
            in_auction=True,
            screen_type="board",
            round_num=5,
            phase="出价阶段",
            venue="xingui",
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settlements.jsonl"
            with mock.patch.dict(
                os.environ, {"ZZZ_SETTLEMENT_LOG": str(path)}, clear=False
            ):
                engine._publish_snapshot(final_state, pred, advice)
                engine._publish_snapshot(self._debrief(), debrief_pred, debrief_advice)
                engine._publish_snapshot(self._debrief(), debrief_pred, debrief_advice)
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["schema_version"], 1)
        self.assertEqual(row["run_id"], "run-test")
        self.assertTrue(row["match_id"])
        self.assertIsInstance(row["trajectory"], list)
        self.assertTrue(row["trajectory"])
        self.assertEqual(row["ground_truth"]["box_value"], 2_544_900)
        self.assertEqual(row["error_metrics"]["pred_vs_truth_diff"], -44_900)
        self.assertEqual(row["final_prediction"]["expected_total"], 2_500_000)
        self.assertEqual(row["final_advice"], debrief_advice)

    def test_incomplete_debrief_with_result_writes_immediately(self) -> None:
        engine = self._engine()
        incomplete = self._debrief()
        assert incomplete.debrief is not None
        incomplete.debrief.is_complete = False
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settlements.jsonl"
            with mock.patch.dict(
                os.environ, {"ZZZ_SETTLEMENT_LOG": str(path)}, clear=False
            ):
                engine._publish_snapshot(incomplete, make_prediction(), {})
                self.assertTrue(path.exists())
                # A later board/idle frame must not append a duplicate row.
                engine._publish_snapshot(MatchState(screen_type="idle"), None, {})
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["ground_truth"]["is_complete"])
        self.assertIn("1P", rows[0]["ground_truth"]["player_pnls"])

    def test_debrief_with_profit_but_no_pnl_table_still_writes(self) -> None:
        engine = self._engine()
        partial = self._debrief()
        assert partial.debrief is not None
        partial.debrief.is_complete = False
        partial.debrief.player_pnls = {}
        partial.debrief.winner_profit = -91_305
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settlements.jsonl"
            with mock.patch.dict(
                os.environ, {"ZZZ_SETTLEMENT_LOG": str(path)}, clear=False
            ):
                engine._publish_snapshot(partial, make_prediction(), {})
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["ground_truth"]["winner_profit"], -91_305)

    def test_settlement_not_written_without_env(self) -> None:
        engine = self._engine()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settlements.jsonl"
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ZZZ_SETTLEMENT_LOG", None)
                engine._publish_snapshot(self._debrief(), make_prediction(), {})
            self.assertFalse(path.exists())

    def test_build_settlement_record_contract(self) -> None:
        state = self._debrief()
        record = build_settlement_record(
            state,
            make_prediction(total=2_600_000),
            {"final_bid": {"action": "raise"}},
            [{"round": 1}],
            "m1",
            run_id="r1",
            fallback=True,
        )
        self.assertEqual(record["schema_version"], 1)
        self.assertEqual(record["run_id"], "r1")
        self.assertEqual(record["match_id"], "m1")
        self.assertEqual(record["trajectory"], [{"round": 1}])
        self.assertEqual(record["ground_truth"]["box_value"], 2_544_900)
        self.assertEqual(record["error_metrics"]["pred_vs_truth_diff"], 55_100)
        self.assertTrue(record["error_metrics"]["fallback"])


class OverlayCaptureEnvTests(unittest.TestCase):
    def test_capture_visibility_env_default_and_override(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ZZZ_HUD_CAPTURE_VISIBLE", None)
            hidden = HudController(cfg=dict(DEFAULT_CONFIG))
            self.assertTrue(hidden.capture_excluded)
            self.assertFalse(hidden.capture_visible)

        with mock.patch.dict(os.environ, {"ZZZ_HUD_CAPTURE_VISIBLE": "1"}, clear=False):
            visible = HudController(cfg=dict(DEFAULT_CONFIG))
            self.assertFalse(visible.capture_excluded)
            self.assertTrue(visible.capture_visible)

        with mock.patch.dict(os.environ, {"ZZZ_HUD_CAPTURE_VISIBLE": "0"}, clear=False):
            zero = HudController(cfg=dict(DEFAULT_CONFIG))
            self.assertTrue(zero.capture_excluded)


class CliLanTests(unittest.TestCase):
    def test_cli_defaults_to_lan_bind_without_opening_browser(self) -> None:
        from zzz_auction.cli import (
            _build_parser,
            _format_access_lines,
            _local_connect_host,
            _resolve_launch_options,
        )

        args = _build_parser().parse_args([])
        self.assertIsNone(args.host)
        self.assertFalse(args.console)
        self.assertFalse(args.open_browser)
        self.assertEqual(_resolve_launch_options(args, {}), ("0.0.0.0", False))

        self.assertEqual(_local_connect_host("0.0.0.0"), "127.0.0.1")
        self.assertEqual(_local_connect_host("::"), "127.0.0.1")
        self.assertEqual(_local_connect_host("127.0.0.1"), "127.0.0.1")

        lan_lines = "\n".join(
            _format_access_lines("0.0.0.0", 8765, lan_ips=["192.168.1.50"])
        )
        self.assertIn("http://127.0.0.1:8765", lan_lines)
        self.assertIn("http://192.168.1.50:8765", lan_lines)

        local_only = "\n".join(
            _format_access_lines("127.0.0.1", 8765, lan_ips=["192.168.1.50"])
        )
        self.assertIn("http://127.0.0.1:8765", local_only)
        self.assertNotIn("192.168.1.50", local_only)

    def test_cli_launch_options_support_local_only_and_dual_screen_browser(
        self,
    ) -> None:
        from zzz_auction.cli import _build_parser, _resolve_launch_options

        parser = _build_parser()
        default_args = parser.parse_args([])
        self.assertEqual(
            _resolve_launch_options(
                default_args, {"lan_access": False, "auto_open_browser": True}
            ),
            ("127.0.0.1", True),
        )
        self.assertEqual(
            _resolve_launch_options(
                parser.parse_args(["--local-only", "--console"]),
                {"lan_access": True, "auto_open_browser": False},
            ),
            ("127.0.0.1", True),
        )
        self.assertEqual(
            _resolve_launch_options(
                parser.parse_args(["--lan", "--no-browser"]),
                {"lan_access": False, "auto_open_browser": True},
            ),
            ("0.0.0.0", False),
        )
        self.assertEqual(
            _resolve_launch_options(
                parser.parse_args(["--host", "127.0.0.2"]),
                {"lan_access": True, "auto_open_browser": False},
            ),
            ("127.0.0.2", False),
        )


class SnipeDecisionLabelTests(unittest.TestCase):
    def test_three_tiers_are_readable(self):
        rush = snipe_decision_label(
            SnipeDecision(True, 0.7, 100_000, 500_000, "ev high")
        )
        self.assertEqual(rush["decision"], "rush")
        self.assertEqual(rush["label"], "建议抢拍")
        self.assertEqual(rush["tone"], "good")

        wait = snipe_decision_label(
            SnipeDecision(True, 0.3, 100_000, 50_000, "uncertain")
        )
        self.assertEqual(wait["decision"], "wait")
        self.assertEqual(wait["label"], "观望抢拍")

        avoid = snipe_decision_label(
            SnipeDecision(False, 0.2, 100_000, -100_000, "ev low")
        )
        self.assertEqual(avoid["decision"], "avoid")
        self.assertEqual(avoid["label"], "放弃抢拍")
        self.assertEqual(avoid["tone"], "bad")


class CharacterSlugAliasTest(unittest.TestCase):
    def test_canonical_slugs_resolve(self) -> None:
        self.assertEqual(skill_for("pelios").free_clues, 3)
        self.assertEqual(skill_for("severian").auction_bonus_full_items, 2)
        self.assertEqual(free_clue_budget("pelios", used=1), 2)

    def test_legacy_slugs_resolve_via_aliases(self) -> None:
        for legacy, canonical in SLUG_ALIASES.items():
            self.assertEqual(skill_for(legacy), skill_for(canonical), legacy)
        self.assertEqual(free_clue_budget("pelloy", used=2), 1)
        self.assertEqual(skill_for("  SEVE  ").slug, "severian")


class SnipePhaseRegressionTests(unittest.TestCase):
    def _players(self):
        return [
            PlayerSlot(seat=1, character_slug="wanzhou", is_self=True),
            PlayerSlot(seat=2, character_slug="lemier"),
        ]

    def test_snipe_phase_is_already_triggered_and_never_suggests_waiting(self):
        state = MatchState(
            in_auction=True,
            round_num=4,
            phase="抢拍阶段",
            venue="fuhao",
            players=self._players(),
        )
        advice = build_advice(
            state,
            make_prediction(total=3_000_000, p50=3_000_000),
            load_venue_economics("fuhao"),
        )
        snipe = advice["snipe"]
        self.assertTrue(snipe["triggered"])
        self.assertEqual(snipe["decision"], "triggered")
        self.assertFalse(snipe["should_snipe"])
        self.assertEqual(snipe["label"], "抢拍已触发")
        self.assertEqual(snipe["reason"], "抢拍已触发 · 即将进入最终拍卖")
        self.assertNotIn("先观察", snipe["reason"])
        self.assertNotIn("先观察", snipe["reason_short"])
        self.assertEqual(snipe["expected_total"], 3_000_000)
        self.assertEqual(snipe["recommended_bid_fair"], 750_000)
        self.assertIn("抢拍已触发 · 即将进入最终拍卖", advice["phase_banner"])
        self.assertNotIn("抢拍窗口", advice["phase_banner"])

        from zzz_auction.hud_renderer import _build_action

        tone, tag, text, tail = _build_action(
            {"in_auction": True, "round_num": 4, "phase": "抢拍阶段"},
            advice,
            {"running": True},
            {"expected_total": 3_000_000, "recommended_bid_fair": 2_600_000},
        )
        self.assertEqual((tone, tag), ("warn", "抢拍已触发"))
        self.assertEqual(text, "抢拍已触发 · 即将进入最终拍卖")
        self.assertIn("E[V]", tail)
        self.assertIn("建议上限", tail)
        self.assertNotIn("先观察", f"{text}{tail}")

    def test_any_seat_snipe_event_or_behavior_marks_triggered(self):
        event_state = MatchState(
            in_auction=True,
            round_num=2,
            phase="公共线索",
            venue="fuhao",
            players=self._players(),
            events=[
                MatchEvent(
                    round_num=2,
                    phase="公共线索",
                    seat=3,
                    event_type="snipe_rush",
                    is_self=False,
                )
            ],
        )
        behavior_state = MatchState(
            in_auction=True,
            round_num=2,
            phase="公共线索",
            venue="fuhao",
            players=self._players(),
            behavior=[PlayerBehaviorSummary(seat=2, slug="lemier", sniped_rounds=[2])],
        )
        prediction = make_prediction(total=3_000_000, p50=3_000_000)
        econ = load_venue_economics("fuhao")
        for state in (event_state, behavior_state):
            snipe = build_advice(state, prediction, econ)["snipe"]
            self.assertTrue(snipe["triggered"])
            self.assertFalse(snipe["should_snipe"])
            self.assertEqual(snipe["decision"], "triggered")
            self.assertEqual(snipe["reason"], "抢拍已触发 · 即将进入最终拍卖")

    def test_r2_normal_phase_keeps_snipe_evaluation_and_early_cost(self):
        state = MatchState(
            in_auction=True,
            round_num=2,
            phase="公共线索",
            venue="fuhao",
            players=self._players(),
            early_bid_cost=250_000,
        )
        advice = build_advice(
            state,
            make_prediction(total=3_000_000, p50=3_000_000),
            load_venue_economics("fuhao"),
        )
        snipe = advice["snipe"]
        self.assertFalse(snipe["triggered"])
        self.assertIn(snipe["decision"], {"rush", "wait", "avoid"})
        self.assertEqual(snipe["early_bid_cost"], 250_000)
        self.assertEqual(snipe["cost"], 250_000)
        self.assertIn("250,000", snipe["reason"])


class CharacterAvatarVariantTests(unittest.TestCase):
    def test_variants_load_as_supplementary_templates_for_existing_slugs(self):
        profiles = load_characters()
        variants = load_character_avatar_variants()
        self.assertEqual(sum(len(paths) for paths in variants.values()), 25)
        self.assertEqual(set(variants), set(profiles))
        self.assertEqual(len(variants["lemier"]), 4)

        rows = load_character_avatars()
        self.assertEqual(len(rows), len(profiles) + 25)
        self.assertEqual({row[0] for row in rows}, set(profiles))
        self.assertGreaterEqual(sum(1 for row in rows if row[0] == "lemier"), 1 + 4)

    def test_variant_crops_match_owner_and_aggregate_by_slug(self):
        for slug, paths in load_character_avatar_variants().items():
            images = [_imread_unicode(path, cv2.IMREAD_COLOR) for path in paths]
            players = match_player_crops(images, threshold=0.50, margin=0.02)
            self.assertEqual(
                [player.character_slug for player in players],
                [slug] * len(paths),
                f"{slug}: {[p.name for p in paths]}",
            )
            for player in players:
                self.assertGreaterEqual(player.avatar_score, 0.85)
                candidate_slugs = [c.slug for c in player.top_candidates]
                self.assertEqual(len(candidate_slugs), len(set(candidate_slugs)))
                self.assertLessEqual(len(candidate_slugs), 4)

        # The vision facade delegates to the same slug-aggregated matcher.
        sample = _imread_unicode(
            next(iter(load_character_avatar_variants()["fioni"])),
            cv2.IMREAD_COLOR,
        )
        (player,) = vision_match_player_crops([sample], threshold=0.50)
        self.assertEqual(player.character_slug, "fioni")

    def test_release_script_copies_and_verifies_variant_directory(self):
        script = (
            Path(__file__).resolve().parents[1] / "packaging" / "build_release.ps1"
        ).read_text(encoding="utf-8")
        self.assertIn("characters_variants", script)
        self.assertIn('Join-Path $RepoRoot "data"', script)


class ClueAuctionNextBidTests(unittest.TestCase):
    def _state(self) -> MatchState:
        return MatchState(
            round_num=2,
            phase="线索拍卖",
            players=[PlayerSlot(seat=1, character_slug="kafka", is_self=True)],
        )

    def test_passes_when_next_bid_exceeds_max_wtp_even_if_current_bid_does_not(self):
        prediction = make_prediction(
            total=200_000, p25=150_000, p50=200_000
        ).model_copy(update={"recommended_bid_fair": 650_000})
        offer = ClueOffer(
            card_index=1,
            offer_type="auction",
            quality=4,
            category_id=3,
            price=10_000,
            current_bid=15_600,
            next_bid=18_200,
            text="显示数量",
        )
        advice = advise_clue_auction(self._state(), prediction, offer)
        self.assertGreater(advice["max_wtp"], 15_600)
        self.assertLess(advice["max_wtp"], 18_200)
        self.assertEqual(advice["action"], "pass")
        self.assertEqual(advice["current_bid"], 15_600)
        self.assertEqual(advice["next_bid"], 18_200)
        self.assertIn("下一手需出 18,200（当前最高 15,600），Max WTP", advice["reason"])

        # Legacy offers that only carry current_bid/price still evaluate on it.
        legacy = offer.model_copy(update={"next_bid": 0, "price": 15_600})
        legacy_advice = advise_clue_auction(self._state(), prediction, legacy)
        self.assertEqual(legacy_advice["action"], "bid")
        self.assertEqual(legacy_advice["current_bid"], 15_600)
        self.assertEqual(legacy_advice["next_bid"], 15_600)
        self.assertIn("当前最高价 15,600", legacy_advice["reason"])
        self.assertNotIn("下一手需出", legacy_advice["reason"])

    def test_build_advice_ranks_auction_cards_by_next_bid_margin(self):
        prediction = make_prediction(
            total=200_000, p25=150_000, p50=200_000
        ).model_copy(update={"recommended_bid_fair": 50_000})
        state = self._state()
        state.round_offers = [
            ClueOffer(
                card_index=1,
                offer_type="auction",
                quality=4,
                category_id=3,
                price=10_000,
                current_bid=10_000,
                next_bid=18_000,
                text="显示数量",
            ),
            ClueOffer(
                card_index=2,
                offer_type="auction",
                quality=4,
                category_id=3,
                price=10_000,
                current_bid=16_000,
                next_bid=17_000,
                text="显示数量",
            ),
        ]
        auction = build_advice(state, prediction)["clue_auction"]
        self.assertEqual(auction["card_index"], 2)
        self.assertEqual(auction["next_bid"], 17_000)
        candidates = auction["candidates"]
        self.assertEqual([row["action"] for row in candidates], ["bid", "bid"])
        margins = {
            row["card_index"]: row["max_wtp"] - row["next_bid"] for row in candidates
        }
        self.assertGreater(margins[2], margins[1])


if __name__ == "__main__":
    unittest.main()
