from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from zzz_auction.advisor import (
    advise_clue_auction,
    advise_clue_buy,
    advise_final_bid,
)
from zzz_auction.jev_features import (
    CHARS,
    PHASES,
    SCOPES,
    encode_snapshot,
)
from zzz_auction.jev_inference import (
    AMBIGUOUS_HIGH,
    AMBIGUOUS_LOW,
    JevInferenceEngine,
    predict_snapshot,
    reset_engine,
)
from zzz_auction.models import (
    AggregateClues,
    ClueOffer,
    FinalBidState,
    MatchState,
    PlayerBehaviorSummary,
    PredictionResult,
)
from zzz_auction.policy import (
    S1_CONFIDENCE_THRESHOLD,
    resolve_system_route,
)


def _state(parse_confidence: str = "high") -> MatchState:
    return MatchState(
        round_num=5,
        phase="最终拍卖",
        parse_confidence=parse_confidence,
        clues=AggregateClues(ref_min=1_000_000, ref_max=5_000_000),
        final_bid_state=FinalBidState(remaining_bids=5, max_bids=5),
    )


def _prediction() -> PredictionResult:
    return PredictionResult(
        expected_total=2_400_000,
        median_total=2_300_000,
        p10=1_600_000,
        p25=2_000_000,
        p75=2_800_000,
        p90=3_200_000,
        known_expected=800_000,
        known_min=700_000,
        known_max=900_000,
        unknown_expected=1_600_000,
        estimated_total_cells=24,
        revealed_cells=24,
        unknown_cells=0,
        recommended_bid_safe=1_800_000,
        recommended_bid_fair=2_100_000,
        simulations=256,
        effective_sample_size=256,
    )


def _fake_s1(confidence: float = 0.93, card: float = 0.82, ambiguous: bool = False):
    return SimpleNamespace(
        confidence=confidence,
        card_positive_prob=(card, card, card),
        card_opponent_snipe_prob=(0.31, 0.44, 0.62),
        card_expected_positive_net=(120_000.0, 80_000.0, 20_000.0),
        is_ambiguous=ambiguous,
        score_expected=2_550_000.0,
    )


class JevInferenceTest(unittest.TestCase):
    def setUp(self) -> None:
        reset_engine()

    def tearDown(self) -> None:
        reset_engine()

    def test_cpu_inference_latency_and_outputs(self) -> None:
        engine = JevInferenceEngine()
        self.assertTrue(engine.available, engine.error)
        self.assertEqual(engine.providers, ("CPUExecutionProvider",))
        self.assertEqual(engine.intra_op_threads, 2)

        packet = _state().to_jev_packet()
        first = engine.infer(packet)
        self.assertIsNotNone(first)
        assert first is not None
        self.assertFalse(first.cached)
        self.assertLess(first.latency_ms, 30.0, "System 1 must fit the HUD budget")
        self.assertAlmostEqual(sum(first.score_probs), 1.0, places=4)
        self.assertAlmostEqual(sum(first.choice_probs), 1.0, places=4)
        self.assertEqual(len(first.card_positive_prob), 3)
        self.assertGreaterEqual(first.score_expected, first.ref_min)
        self.assertLessEqual(first.score_expected, first.ref_max)

        second = engine.infer(packet)
        self.assertIsNotNone(second)
        assert second is not None
        self.assertTrue(second.cached)
        self.assertEqual(second.latency_ms, 0.0)

    def test_state_signature_cache_and_invalidation(self) -> None:
        engine = JevInferenceEngine()
        self.assertTrue(engine.available, engine.error)
        packet = _state().to_jev_packet()
        first = engine.infer(packet)
        self.assertIsNotNone(first)

        # players_behavior is intentionally outside the cache signature.
        unchanged_key = packet.model_copy(
            update={
                "players_behavior": [
                    PlayerBehaviorSummary(
                        seat=2, character_slug="fioni", spent_est=99_999
                    )
                ]
            }
        )
        cached = engine.infer(unchanged_key)
        self.assertTrue(cached is not None and cached.cached)

        changed = packet.model_copy(update={"sunk_cost": 123_456})
        fresh = engine.infer(changed)
        self.assertTrue(fresh is not None and not fresh.cached)

    def test_missing_or_broken_model_degrades_to_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope.onnx"
            engine = JevInferenceEngine(model_path=missing)
            self.assertFalse(engine.available)
            self.assertIsNone(engine.infer(_state().to_jev_packet()))
            self.assertIn("not found", engine.error or "")

            broken_path = Path(tmp) / "broken.onnx"
            broken_path.write_bytes(b"not an onnx model")
            broken = JevInferenceEngine(model_path=broken_path)
            self.assertFalse(broken.available)
            self.assertIsNone(broken.infer(_state().to_jev_packet()))

    def test_predict_snapshot_singleton_returns_prediction(self) -> None:
        result = predict_snapshot(_state().to_jev_packet())
        self.assertIsNotNone(result)
        assert result is not None
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)


class SystemRoutingTest(unittest.TestCase):
    def test_route_accepts_high_confidence_system1(self) -> None:
        route = resolve_system_route(_state().to_jev_packet(), _fake_s1())
        self.assertEqual(route.route, "S1")
        self.assertGreaterEqual(route.confidence, S1_CONFIDENCE_THRESHOLD)

    def test_route_falls_back_below_threshold(self) -> None:
        route = resolve_system_route(
            _state().to_jev_packet(), _fake_s1(confidence=0.84)
        )
        self.assertEqual(route.route, "S2")
        self.assertIn("85%", route.reason)

    def test_route_falls_back_on_low_parse_confidence(self) -> None:
        route = resolve_system_route(
            _state(parse_confidence="low").to_jev_packet(),
            _fake_s1(confidence=0.99),
        )
        self.assertEqual(route.route, "S2")
        self.assertIn("OCR", route.reason)

    def test_route_falls_back_on_coin_flip_probability(self) -> None:
        card = (AMBIGUOUS_LOW + AMBIGUOUS_HIGH) / 2.0
        route = resolve_system_route(_state().to_jev_packet(), _fake_s1(card=card))
        self.assertEqual(route.route, "S2")
        self.assertTrue(route.ambiguous)

    def test_route_falls_back_without_valid_interval(self) -> None:
        state = _state()
        state.clues = state.clues.model_copy(update={"ref_min": None, "ref_max": None})
        route = resolve_system_route(state.to_jev_packet(), _fake_s1())
        self.assertEqual(route.route, "S2")

    def test_route_ignores_non_top_card_in_coin_flip_band(self) -> None:
        s1 = _fake_s1(confidence=0.93)
        # Only the top card (0.90) matters; a non-top card near 0.50 must not
        # force the whole decision into S2.
        s1.card_positive_prob = (0.90, 0.50, 0.10)
        route = resolve_system_route(_state().to_jev_packet(), s1)
        self.assertEqual(route.route, "S1")
        self.assertFalse(route.ambiguous)

    def test_route_flags_close_top_card_in_coin_flip_band(self) -> None:
        s1 = _fake_s1(confidence=0.93)
        s1.card_positive_prob = (0.50, 0.46, 0.04)
        route = resolve_system_route(_state().to_jev_packet(), s1)
        self.assertEqual(route.route, "S2")
        self.assertTrue(route.ambiguous)

    def test_advisor_uses_system1_when_trusted(self) -> None:
        with patch(
            "zzz_auction.jev_inference.predict_snapshot", return_value=_fake_s1()
        ):
            advice = advise_final_bid(_state(), _prediction())
        self.assertEqual(advice["decision_route"], "S1")
        self.assertIn("system1", advice)

    def test_advisor_falls_back_to_system2_when_low_confidence(self) -> None:
        with patch(
            "zzz_auction.jev_inference.predict_snapshot",
            return_value=_fake_s1(confidence=0.60),
        ):
            advice = advise_final_bid(_state(), _prediction())
        self.assertEqual(advice["decision_route"], "S2")

    def test_advisor_falls_back_to_system2_when_model_missing(self) -> None:
        with patch("zzz_auction.jev_inference.predict_snapshot", return_value=None):
            advice = advise_final_bid(_state(), _prediction())
        self.assertEqual(advice["decision_route"], "S2")
        self.assertIsNone(advice["system1"])


class FeatureContractTest(unittest.TestCase):
    def test_vocabularies_match_v3_training(self) -> None:
        self.assertEqual(
            PHASES,
            ("线索购买", "公共线索", "线索拍卖", "抢拍阶段", "最终拍卖", "结算"),
        )
        self.assertEqual(
            CHARS,
            (
                "miyabi",
                "lemier",
                "vivian",
                "fioni",
                "kafka",
                "wanzhou",
                "yeshunguang",
                "nangongyu",
                "ellen",
                "nicole",
                "pelios",
                "severian",
            ),
        )
        self.assertEqual(
            SCOPES,
            (
                "highest_quality",
                "highest_value",
                "max_cells",
                "random",
                "specific_quality",
                "specific_category",
                "specific_size",
                "all_items",
                "unknown",
            ),
        )

    def test_legacy_phase_maps_to_final_auction(self) -> None:
        state_vec, query_vecs = encode_snapshot(
            {"phase": "出价阶段", "clue_offers": []}
        )
        self.assertEqual(state_vec.shape, (1, 1, 64))
        self.assertEqual(query_vecs.shape, (1, 3, 16))
        self.assertEqual(state_vec.dtype, np.float32)
        self.assertEqual(query_vecs.dtype, np.float32)
        phase_bits = state_vec[0, 0, 4:10]
        self.assertEqual(float(phase_bits[4]), 1.0)
        self.assertEqual(float(phase_bits.sum()), 1.0)

    def test_legacy_character_aliases_hit_canonical_slots(self) -> None:
        state_vec, _ = encode_snapshot(
            {
                "seat_characters": ["pelloy", "seve", "perois", "ju_fufu"],
                "clue_offers": [],
            }
        )
        seat_block = state_vec[0, 0, 24:44]
        # Character id sits at the first dimension of each 5-dim seat block.
        self.assertAlmostEqual(float(seat_block[0]), (10 + 1) / 12.0, places=6)
        self.assertAlmostEqual(float(seat_block[5]), (11 + 1) / 12.0, places=6)
        self.assertAlmostEqual(float(seat_block[10]), (10 + 1) / 12.0, places=6)
        self.assertAlmostEqual(float(seat_block[15]), (11 + 1) / 12.0, places=6)

    def test_query_flags_and_aggregate_scope(self) -> None:
        _, query_vecs = encode_snapshot(
            {
                "clue_offers": [
                    {
                        "card_index": 1,
                        "offer_type": "buy",
                        "quality": 3,
                        "reveal_count": 3,
                        "reveal_dims": ["count", "total_value"],
                        "target_scope": "highest_quality",
                    },
                    {
                        "card_index": 2,
                        "offer_type": "auction",
                        "quality": 6,
                        "reveal_count": 1,
                        "reveal_dims": ["quality"],
                        "target_scope": "max_cells",
                    },
                ]
            }
        )
        q = query_vecs[0]
        self.assertAlmostEqual(float(q[0, 3]), 3 / 6.0, places=6)
        self.assertAlmostEqual(float(q[0, 7]), 3 / 6.0, places=6)
        self.assertEqual(float(q[0, 14]), 1.0)
        self.assertEqual(float(q[0, 15]), 1.0)
        self.assertAlmostEqual(float(q[0, 8]), (0 + 1) / 9.0, places=6)

        self.assertAlmostEqual(float(q[1, 3]), 6 / 6.0, places=6)
        self.assertAlmostEqual(float(q[1, 7]), 1 / 6.0, places=6)
        # "quality" alone is a per-item reveal, not an aggregate card.
        self.assertEqual(float(q[1, 14]), 0.0)
        self.assertEqual(float(q[1, 15]), 1.0)
        self.assertAlmostEqual(float(q[1, 8]), (2 + 1) / 9.0, places=6)

    def test_state_dims_54_to_64_stay_zero(self) -> None:
        state = MatchState(
            venue="fuhao",
            round_num=5,
            phase="最终拍卖",
            clues=AggregateClues(ref_min=1_000_000, ref_max=5_000_000),
            sunk_cost=900_000,
        )
        state_vec, _ = encode_snapshot(state.to_jev_packet())
        self.assertTrue(np.all(state_vec[0, 0, 54:64] == 0.0))


class ClueBiasRemovalTest(unittest.TestCase):
    def setUp(self) -> None:
        reset_engine()

    def tearDown(self) -> None:
        reset_engine()

    def _clue_state(self) -> MatchState:
        return MatchState(
            venue="fuhao",
            round_num=4,
            phase="线索拍卖",
            parse_confidence="high",
            clues=AggregateClues(ref_min=1_000_000, ref_max=5_000_000),
        )

    def test_clue_buy_ignores_system1_card_signal(self) -> None:
        state = self._clue_state()
        offers = [
            ClueOffer(card_index=1, offer_type="buy", quality=4, price=20_000),
            ClueOffer(card_index=2, offer_type="buy", quality=2, price=8_000),
        ]
        prediction = _prediction()
        with patch(
            "zzz_auction.jev_inference.predict_snapshot", return_value=_fake_s1()
        ):
            s1 = advise_clue_buy(state, prediction, offers)
        with patch("zzz_auction.jev_inference.predict_snapshot", return_value=None):
            s2 = advise_clue_buy(state, prediction, offers)
        self.assertEqual(s1["decision_route"], "S1")
        self.assertEqual(s2["decision_route"], "S2")
        s1_nets = [row["net_gain"] for row in s1["offers"]]
        s2_nets = [row["net_gain"] for row in s2["offers"]]
        self.assertEqual(s1_nets, s2_nets)

    def test_clue_auction_ignores_system1_card_signal(self) -> None:
        state = self._clue_state()
        offer = ClueOffer(
            card_index=1,
            offer_type="auction",
            quality=4,
            price=30_000,
            current_bid=30_000,
            high_bid=30_000,
        )
        prediction = _prediction()
        with patch(
            "zzz_auction.jev_inference.predict_snapshot", return_value=_fake_s1()
        ):
            s1 = advise_clue_auction(state, prediction, offer)
        with patch("zzz_auction.jev_inference.predict_snapshot", return_value=None):
            s2 = advise_clue_auction(state, prediction, offer)
        self.assertEqual(s1["decision_route"], "S1")
        self.assertEqual(s2["decision_route"], "S2")
        self.assertEqual(s1["max_wtp"], s2["max_wtp"])
        self.assertEqual(s1["action"], s2["action"])

    def test_final_bid_preserves_system2_objective_valuation(self) -> None:
        with patch(
            "zzz_auction.jev_inference.predict_snapshot", return_value=_fake_s1()
        ):
            s1 = advise_final_bid(_state(), _prediction())
        with patch("zzz_auction.jev_inference.predict_snapshot", return_value=None):
            s2 = advise_final_bid(_state(), _prediction())
        self.assertEqual(s1["decision_route"], "S1")
        self.assertEqual(s1["expected_value"], s2["expected_value"])


if __name__ == "__main__":
    unittest.main()
