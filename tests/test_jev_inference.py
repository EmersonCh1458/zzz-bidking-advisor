from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from zzz_auction.advisor import advise_final_bid
from zzz_auction.jev_inference import (
    AMBIGUOUS_HIGH,
    AMBIGUOUS_LOW,
    JevInferenceEngine,
    predict_snapshot,
    reset_engine,
)
from zzz_auction.models import (
    AggregateClues,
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


if __name__ == "__main__":
    unittest.main()
