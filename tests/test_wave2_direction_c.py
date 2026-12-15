from __future__ import annotations

import unittest

import numpy as np

from zzz_auction.advisor import advise_clue_auction, advise_clue_buy
from zzz_auction.characters import CharacterConstraints
from zzz_auction.models import (
    ClueOffer,
    FinalBidState,
    MatchEvent,
    MatchState,
    PlayerBehaviorSummary,
    PlayerSlot,
    PredictionResult,
)
from zzz_auction.ocr_parsers import parse_quality
from zzz_auction.policy import (
    STYLE_AGGRESSIVE,
    STYLE_DIVIDEND,
    STYLE_SNIPER,
    infer_dynamic_opponent_posteriors,
    load_venue_economics,
    plan_final_bid,
)
from zzz_auction.vision import BoardVisionParser, parse_clue_structure, parse_offer_text


def _prediction(
    total: float = 1_500_000.0,
    p25: float = 800_000.0,
    p75: float = 2_200_000.0,
) -> PredictionResult:
    return PredictionResult(
        expected_total=total,
        median_total=total,
        p10=total * 0.6,
        p25=p25,
        p75=p75,
        p90=total * 1.4,
        known_expected=total * 0.5,
        known_min=int(total * 0.2),
        known_max=int(total * 0.5),
        unknown_expected=total * 0.5,
        estimated_total_cells=110,
        revealed_cells=10,
        unknown_cells=60,
        recommended_bid_safe=600_000,
        recommended_bid_fair=800_000,
        simulations=200,
        effective_sample_size=180,
    )


def _offer(**kwargs: object) -> ClueOffer:
    base = dict(
        card_index=1,
        offer_type="buy",
        quality=5,
        price=6_000,
        text="",
    )
    base.update(kwargs)
    return ClueOffer(**base)


class ClueDownstreamEvRankingTests(unittest.TestCase):
    def test_redundant_six_star_clue_loses_to_variance_reducer(self) -> None:
        state = MatchState(round_num=3, venue="xingui")
        constraints = CharacterConstraints(exhausted_qualities={6})
        redundant = _offer(
            card_index=1,
            quality=6,
            target_scope="specific_quality",
            target_value="6",
            reveal_count=1,
            reveal_dims=["quality"],
            text="显示6★藏品品质",
        )
        reducer = _offer(
            card_index=2,
            quality=1,
            target_scope="random",
            reveal_count=99,
            reveal_dims=["full"],
            text="显示全部藏品的完整信息",
        )
        result = advise_clue_buy(
            state, _prediction(), [redundant, reducer], constraints=constraints
        )
        rows = {row["card_index"]: row for row in result["offers"]}
        self.assertEqual(result["card_index"], 2)
        self.assertGreater(rows[2]["expected_gain"], rows[1]["expected_gain"])
        self.assertLess(rows[1]["information_novelty"], 0.2)
        self.assertTrue(
            any("下游 ΔEV" in note for note in rows[2]["notes"]),
            msg=rows[2]["notes"],
        )

    def test_auction_uplift_is_downstream_ev_not_star_tier(self) -> None:
        state = MatchState(round_num=3, venue="xingui")
        constraints = CharacterConstraints(exhausted_qualities={6})
        redundant = _offer(
            card_index=1,
            offer_type="auction",
            quality=6,
            current_bid=8_000,
            high_bid=8_000,
            target_scope="specific_quality",
            target_value="6",
            reveal_count=1,
            reveal_dims=["quality"],
            text="拍卖 6★藏品品质",
        )
        reducer = _offer(
            card_index=2,
            offer_type="auction",
            quality=1,
            current_bid=8_000,
            high_bid=8_000,
            target_scope="random",
            reveal_count=99,
            reveal_dims=["full"],
            text="拍卖 全部藏品的完整信息",
        )
        redundant_advice = advise_clue_auction(
            state, _prediction(), redundant, constraints=constraints
        )
        reducer_advice = advise_clue_auction(
            state, _prediction(), reducer, constraints=constraints
        )
        self.assertGreater(
            reducer_advice["expected_uplift"], redundant_advice["expected_uplift"]
        )


def _base_final_state() -> MatchState:
    return MatchState(
        round_num=4,
        phase="终拍",
        venue="xingui",
        players=[PlayerSlot(seat=1, character_slug="kafka", is_self=True)],
        final_bid_state=FinalBidState(
            my_bid=1_600_000,
            min_bid=250_000,
            remaining_bids=5,
            step_options=[250_000],
            is_leading=False,
        ),
    )


def _with_opponent(
    state: MatchState,
    slug: str,
    behavior: PlayerBehaviorSummary,
    events: list[MatchEvent],
) -> MatchState:
    return state.model_copy(
        update={
            "players": list(state.players) + [PlayerSlot(seat=2, character_slug=slug)],
            "behavior": [behavior],
            "events": events,
        }
    )


def _aggressive_state() -> MatchState:
    return _with_opponent(
        _base_final_state(),
        "fioni",
        PlayerBehaviorSummary(
            seat=2,
            character_slug="fioni",
            spent_est=3_000_000,
            clues_won=4,
            skill_counter={"snipe_bonus_clues": 4},
        ),
        [
            MatchEvent(
                seq=index,
                round_num=4,
                phase="终拍",
                seat=2,
                event_type="bid_clue",
            )
            for index in range(1, 9)
        ],
    )


def _camper_state() -> MatchState:
    return _with_opponent(
        _base_final_state(),
        "pelios",
        PlayerBehaviorSummary(
            seat=2, character_slug="pelios", spent_est=0, clues_won=0
        ),
        [
            MatchEvent(
                seq=index,
                round_num=4,
                phase="终拍",
                seat=2,
                event_type="pass",
            )
            for index in range(1, 5)
        ],
    )


class DynamicOpponentPosteriorTests(unittest.TestCase):
    def test_posteriors_normalise_and_track_behaviour_and_events(self) -> None:
        aggressive = infer_dynamic_opponent_posteriors(_aggressive_state())[2]
        self.assertAlmostEqual(sum(aggressive.values()), 1.0, places=6)
        self.assertEqual(max(aggressive, key=aggressive.get), STYLE_AGGRESSIVE)

        camper = infer_dynamic_opponent_posteriors(_camper_state())[2]
        self.assertAlmostEqual(sum(camper.values()), 1.0, places=6)
        self.assertEqual(max(camper, key=camper.get), STYLE_DIVIDEND)

        sniper_state = _with_opponent(
            _base_final_state(),
            "vivian",
            PlayerBehaviorSummary(
                seat=2,
                character_slug="vivian",
                spent_est=150_000,
                clues_won=1,
                sniped_rounds=[2, 3],
                skill_counter={"clues_stolen": 2},
            ),
            [
                MatchEvent(
                    seq=1,
                    round_num=4,
                    phase="终拍",
                    seat=2,
                    event_type="snipe_rush",
                ),
                MatchEvent(
                    seq=2,
                    round_num=4,
                    phase="终拍",
                    seat=2,
                    event_type="final_bid",
                ),
            ],
        )
        sniper = infer_dynamic_opponent_posteriors(sniper_state)[2]
        self.assertAlmostEqual(sum(sniper.values()), 1.0, places=6)
        self.assertEqual(max(sniper, key=sniper.get), STYLE_SNIPER)

    def test_evidence_only_seat_still_gets_a_posterior(self) -> None:
        state = _base_final_state().model_copy(
            update={
                "behavior": [
                    PlayerBehaviorSummary(
                        seat=3,
                        character_slug="fioni",
                        spent_est=2_000_000,
                        clues_won=3,
                    )
                ],
                "events": [
                    MatchEvent(
                        seq=1,
                        round_num=4,
                        phase="终拍",
                        seat=3,
                        event_type="bid_clue",
                    )
                ],
            }
        )
        posterior = infer_dynamic_opponent_posteriors(state)[3]
        self.assertAlmostEqual(sum(posterior.values()), 1.0, places=6)
        self.assertEqual(max(posterior, key=posterior.get), STYLE_AGGRESSIVE)

    def test_aggressive_pressure_moves_boundary_to_dividend(self) -> None:
        prediction = _prediction(total=2_200_000, p25=1_650_000, p75=2_640_000)
        economics = load_venue_economics("xingui")
        baseline = plan_final_bid(prediction, _base_final_state(), economics)
        aggressive = plan_final_bid(prediction, _aggressive_state(), economics)
        self.assertEqual(baseline.action, "raise")
        self.assertEqual(aggressive.action, "abandon")
        self.assertIn("动态对手画像", aggressive.reason)
        self.assertIn("激进抬价", aggressive.reason)
        self.assertIn("动态对手缓冲", aggressive.reason)

    def test_camper_pressure_keeps_raise_and_notes_style(self) -> None:
        prediction = _prediction(total=2_200_000, p25=1_650_000, p75=2_640_000)
        economics = load_venue_economics("xingui")
        plan = plan_final_bid(prediction, _camper_state(), economics)
        self.assertEqual(plan.action, "raise")
        self.assertIn("苟分吃分红", plan.reason)

    def test_leading_is_still_never_raised_under_aggressive_pressure(self) -> None:
        prediction = _prediction(total=2_200_000, p25=1_650_000, p75=2_640_000)
        state = _aggressive_state().model_copy(
            update={
                "final_bid_state": FinalBidState(
                    my_bid=2_600_000,
                    min_bid=250_000,
                    remaining_bids=5,
                    step_options=[250_000],
                    is_leading=True,
                )
            }
        )
        plan = plan_final_bid(prediction, state, load_venue_economics("xingui"))
        self.assertEqual(plan.action, "hold")
        self.assertEqual(plan.increment, 0)


class StarTierAndAggregateParsingTests(unittest.TestCase):
    def test_quality_parser_covers_one_to_six_stars(self) -> None:
        for quality in range(1, 7):
            self.assertEqual(parse_quality(f"{quality}★"), quality)
            self.assertEqual(parse_quality(f"{quality}星"), quality)
        self.assertEqual(parse_quality("Z级"), 5)

    def test_offer_text_six_star_and_aggregate_phrasings(self) -> None:
        six = parse_offer_text(
            "拍卖 · 6★红色边框 · 当前最高价 12,000", offer_type="auction"
        )
        self.assertEqual(six.quality, 6)
        self.assertEqual(six.target_scope, "specific_quality")
        self.assertIn("quality", six.reveal_dims)
        self.assertEqual(six.current_bid, 12_000)

        total_value = parse_offer_text("购买 · 显示3件藏品的总价值 · 价格 6,000")
        self.assertEqual(total_value.offer_type, "buy")
        self.assertEqual(total_value.reveal_count, 3)
        self.assertIn("total_value", total_value.reveal_dims)
        self.assertIn("count", total_value.reveal_dims)
        self.assertEqual(total_value.price, 6_000)

        avg = parse_clue_structure("查看全部藏品的平均价值")
        self.assertIn("avg_value", avg["reveal_dims"])

        cells = parse_clue_structure("显示全部S级藏品的总占格数")
        self.assertEqual(cells["target_scope"], "specific_quality")
        self.assertIn("total_cells", cells["reveal_dims"])
        self.assertNotIn("cell_size", cells["reveal_dims"])

        count = parse_clue_structure("显示全部藏品的总件数")
        self.assertIn("count", count["reveal_dims"])

        size = parse_clue_structure("显示1×2尺寸的藏品信息")
        self.assertIn("cell_size", size["reveal_dims"])

    def test_red_border_badge_detects_six_star(self) -> None:
        solid = np.zeros((20, 30, 3), dtype=np.uint8)
        solid[:, :, 0] = 0
        solid[:, :, 1] = 255
        solid[:, :, 2] = 255
        self.assertEqual(BoardVisionParser._quality_from_badge(solid), 5)

        ring = np.zeros((20, 30, 3), dtype=np.uint8)
        ring[:, :, 2] = 20
        red = np.array([0, 255, 255], dtype=np.uint8)
        ring[:2, :, :] = red
        ring[-2:, :, :] = red
        ring[:, :2, :] = red
        ring[:, -2:, :] = red
        self.assertEqual(BoardVisionParser._quality_from_badge(ring), 6)


if __name__ == "__main__":
    unittest.main()
