from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from zzz_auction.models import (
    BidRanking,
    FinalBidState,
    MatchState,
    PlayerBehaviorSummary,
    PredictionResult,
)
from zzz_auction.policy import load_venue_economics
from zzz_auction.ppg_policy import (
    PpgFinalPolicyEngine,
    build_final_obs_v4,
)


def _prediction(
    total: float = 2_000_000.0,
    known_min: int = 200_000,
    known_max: int = 3_000_000,
) -> PredictionResult:
    return PredictionResult(
        expected_total=total,
        median_total=total,
        p10=total * 0.6,
        p25=total * 0.75,
        p75=total * 1.2,
        p90=total * 1.4,
        known_expected=float(known_min),
        known_min=known_min,
        known_max=known_max,
        unknown_expected=total - known_min,
        estimated_total_cells=50,
        revealed_cells=12,
        unknown_cells=38,
        recommended_bid_safe=int(total * 0.5),
        recommended_bid_fair=int(total * 0.7),
        simulations=200,
        effective_sample_size=180,
    )


def _state(**kwargs) -> MatchState:
    defaults = dict(
        venue="fuhao",
        sunk_cost=0,
        player_balance=None,
        final_bid_state=FinalBidState(
            rankings=[],
            my_bid=0,
            remaining_bids=5,
            max_bids=5,
            min_bid=600_000,
        ),
    )
    defaults.update(kwargs)
    return MatchState(**defaults)


def _make_engine(logits, belief=None) -> PpgFinalPolicyEngine:
    engine = PpgFinalPolicyEngine(model_path=Path("missing_ppg_model.onnx"))
    session = MagicMock()
    if belief is None:
        belief = np.array([[0.0, 0.1, 0.2, 0.3]], dtype=np.float32)
    session.run.return_value = (
        np.asarray(logits, dtype=np.float32),
        np.asarray(belief, dtype=np.float32),
    )
    engine._session = session
    engine._error = None
    return engine


class BuildFinalObsV4Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.econ = load_venue_economics("fuhao")

    def test_player_balance_is_encoded_and_limits_action_mask(self) -> None:
        state = _state(player_balance=1_000_000)
        obs, mask, steps, cap, _cur_high, min_b = build_final_obs_v4(
            state, _prediction(known_max=3_000_000), self.econ
        )
        self.assertEqual(obs.shape, (1, 33))
        self.assertEqual(mask.shape, (1, 5))
        self.assertEqual(mask.dtype, bool)
        self.assertEqual(cap, 8_000_000)
        self.assertEqual(min_b, 600_000)
        self.assertEqual(steps[0], 0.0)
        # The old wrong attribute ``balance`` left this at cap*1.5 (1.5).
        self.assertAlmostEqual(float(obs[0, 5]), 1_000_000 / 8_000_000, places=6)
        # cur_high=0 -> base 100k; 600k is affordable, 1.1M+ is not.
        self.assertEqual(mask[0].tolist(), [True, True, False, False, False])

    def test_missing_balance_falls_back_to_conservative_cap_buffer(self) -> None:
        obs, _mask, *_ = build_final_obs_v4(
            _state(player_balance=None), _prediction(), self.econ
        )
        self.assertAlmostEqual(float(obs[0, 5]), 1.5, places=6)

    def test_behavior_rows_drive_opponent_features(self) -> None:
        state = _state(
            behavior=[
                PlayerBehaviorSummary(
                    seat=2,
                    clues_won=3,
                    known_clue_count=2,
                    spent_est=800_000,
                    sniped_rounds=[2],
                )
            ],
            final_bid_state=FinalBidState(
                rankings=[
                    BidRanking(rank=1, player="2P", bid=1_600_000, player_verified=True)
                ],
                my_bid=600_000,
                remaining_bids=5,
                max_bids=5,
                min_bid=600_000,
            ),
        )
        obs, _mask, *_ = build_final_obs_v4(state, _prediction(), self.econ)
        # Seat 2 features start at index 18: wins, high_star, spend, sniped, bid.
        self.assertAlmostEqual(float(obs[0, 18]), 3 / 6, places=6)
        self.assertAlmostEqual(float(obs[0, 19]), 2 / 4, places=6)
        self.assertAlmostEqual(float(obs[0, 20]), 800_000 / 8_000_000, places=6)
        self.assertAlmostEqual(float(obs[0, 21]), 1.0, places=6)
        self.assertAlmostEqual(float(obs[0, 22]), 1_600_000 / 8_000_000, places=6)
        # Seats 3 and 4 have no behavior rows -> defaults.
        self.assertAlmostEqual(float(obs[0, 23]), 0.2, places=6)
        self.assertAlmostEqual(float(obs[0, 28]), 0.2, places=6)

    def test_legacy_players_behavior_alias_still_encodes(self) -> None:
        legacy = SimpleNamespace(
            venue="fuhao",
            sunk_cost=0,
            player_balance=2_000_000,
            final_bid_state=FinalBidState(remaining_bids=5, max_bids=5),
            behavior=None,
            players_behavior=[
                PlayerBehaviorSummary(
                    seat=3,
                    clues_won=6,
                    known_clue_count=4,
                    spent_est=4_000_000,
                    sniped_rounds=[2],
                )
            ],
        )
        obs, _mask, *_ = build_final_obs_v4(legacy, _prediction(), self.econ)
        seat3_base = 18 + 5
        self.assertAlmostEqual(float(obs[0, seat3_base]), 1.0, places=6)
        self.assertAlmostEqual(float(obs[0, seat3_base + 1]), 1.0, places=6)
        self.assertAlmostEqual(float(obs[0, seat3_base + 2]), 0.5, places=6)
        self.assertAlmostEqual(float(obs[0, seat3_base + 3]), 1.0, places=6)

    def test_action_mask_blocks_raises_when_already_leading(self) -> None:
        state = _state(
            final_bid_state=FinalBidState(
                rankings=[],
                my_bid=2_000_000,
                remaining_bids=3,
                max_bids=5,
                min_bid=600_000,
                is_leading=True,
            )
        )
        obs, mask, *_ = build_final_obs_v4(
            state, _prediction(known_max=5_000_000), self.econ
        )
        self.assertAlmostEqual(float(obs[0, 11]), 1.0, places=6)
        self.assertEqual(mask[0].tolist(), [True, False, False, False, False])


class PpgEngineInferenceTests(unittest.TestCase):
    def test_masks_illegal_onnx_action_before_argmax_and_probs(self) -> None:
        # Low balance masks all raise actions; the raw logits strongly prefer +500k.
        state = _state(player_balance=100_000)
        prediction = _prediction(
            total=2_000_000, known_min=300_000, known_max=3_000_000
        )
        engine = _make_engine([[0.0, 8.0, 0.0, 0.0, 0.0]])
        advice = engine.infer(state, prediction, load_venue_economics("fuhao"))
        self.assertIsNotNone(advice)
        assert advice is not None
        self.assertEqual(advice.action, "abandon")
        self.assertEqual(advice.action_index, 0)
        self.assertFalse(advice.guard_triggered)
        self.assertGreater(advice.action_probs[0], 0.99)
        self.assertLess(advice.action_probs[1], 1e-6)

    def test_zero_known_min_does_not_trigger_low_floor_guard(self) -> None:
        state = _state(
            final_bid_state=FinalBidState(
                rankings=[
                    BidRanking(rank=1, player="2P", bid=600_000, player_verified=True)
                ],
                my_bid=0,
                remaining_bids=5,
                max_bids=5,
                min_bid=600_000,
            )
        )
        prediction = _prediction(total=2_000_000, known_min=0, known_max=2_000_000)
        engine = _make_engine([[0.0, 6.0, 0.0, 0.0, 0.0]])
        advice = engine.infer(state, prediction, load_venue_economics("fuhao"))
        self.assertIsNotNone(advice)
        assert advice is not None
        self.assertEqual(advice.action, "raise")
        self.assertFalse(advice.guard_triggered)
        self.assertNotIn("低保底护栏禁拍", advice.note)

    def test_low_known_min_with_high_ev_triggers_guard_and_abandons(self) -> None:
        state = _state(
            final_bid_state=FinalBidState(
                rankings=[
                    BidRanking(rank=1, player="2P", bid=600_000, player_verified=True)
                ],
                my_bid=0,
                remaining_bids=5,
                max_bids=5,
                min_bid=600_000,
            )
        )
        # known_min / E[V] = 50k / 2.5M = 2% < 5%; E[V] 2.5M > 3 * max(600k, 600k).
        prediction = _prediction(total=2_500_000, known_min=50_000, known_max=3_000_000)
        engine = _make_engine([[0.0, 6.0, 0.0, 0.0, 0.0]])
        advice = engine.infer(state, prediction, load_venue_economics("fuhao"))
        self.assertIsNotNone(advice)
        assert advice is not None
        self.assertEqual(advice.action, "abandon")
        self.assertEqual(advice.action_index, 0)
        self.assertTrue(advice.guard_triggered)
        self.assertIn("低保底护栏禁拍", advice.note)

    def test_low_floor_guard_overrides_raise_with_abandon(self) -> None:
        state = _state(
            final_bid_state=FinalBidState(
                rankings=[
                    BidRanking(rank=1, player="2P", bid=600_000, player_verified=True)
                ],
                my_bid=0,
                remaining_bids=5,
                max_bids=5,
                min_bid=600_000,
            )
        )
        # known_min / E[V] = 100k / 3M = 3.3% < 5%; E[V] 3M > 3 * max(600k, 600k).
        prediction = _prediction(
            total=3_000_000, known_min=100_000, known_max=3_500_000
        )
        engine = _make_engine([[0.0, 6.0, 0.0, 0.0, 0.0]])
        advice = engine.infer(state, prediction, load_venue_economics("fuhao"))
        self.assertIsNotNone(advice)
        assert advice is not None
        self.assertEqual(advice.action, "abandon")
        self.assertEqual(advice.action_index, 0)
        self.assertTrue(advice.guard_triggered)
        self.assertIn("低保底护栏", advice.note)

    def test_low_floor_guard_does_not_fire_above_ratio_boundary(self) -> None:
        state = _state(
            final_bid_state=FinalBidState(
                rankings=[
                    BidRanking(rank=1, player="2P", bid=600_000, player_verified=True)
                ],
                my_bid=0,
                remaining_bids=5,
                max_bids=5,
                min_bid=600_000,
            )
        )
        # Exactly 5% known floor must not trip the "< 5%" guard.
        prediction = _prediction(
            total=3_000_000, known_min=150_000, known_max=3_500_000
        )
        engine = _make_engine([[0.0, 6.0, 0.0, 0.0, 0.0]])
        advice = engine.infer(state, prediction, load_venue_economics("fuhao"))
        self.assertIsNotNone(advice)
        assert advice is not None
        self.assertEqual(advice.action, "raise")
        self.assertEqual(advice.action_index, 1)
        self.assertFalse(advice.guard_triggered)


class AdvisorPpgShadowIntegrationTests(unittest.TestCase):
    def test_advise_final_bid_attaches_ppg_shadow_without_overriding_primary(
        self,
    ) -> None:
        from unittest.mock import patch
        from zzz_auction.advisor import advise_final_bid

        econ = load_venue_economics("fuhao")
        state = _state(
            final_bid_state=FinalBidState(
                rankings=[
                    BidRanking(rank=1, player="2P", bid=600_000, player_verified=True)
                ],
                my_bid=0,
                remaining_bids=5,
                max_bids=5,
                min_bid=600_000,
            )
        )
        prediction = _prediction(
            total=3_000_000, known_min=600_000, known_max=3_500_000
        )
        fake_shadow = {
            "action": "abandon",
            "action_index": 0,
            "target_bid": 0,
            "increment": 0,
            "confidence": 0.91,
            "guard_triggered": False,
            "s2_warning": "overestimate",
            "note": "PPG影子: 弃权吃分红 (91%)",
        }
        with patch(
            "zzz_auction.advisor.predict_final_bid_shadow", return_value=fake_shadow
        ):
            res = advise_final_bid(state, prediction, state.final_bid_state, econ)
        self.assertEqual(res["action"], "raise")
        self.assertEqual(res["ppg_shadow"], fake_shadow)

    def test_advise_final_bid_survives_ppg_shadow_exception(self) -> None:
        from unittest.mock import patch
        from zzz_auction.advisor import advise_final_bid

        econ = load_venue_economics("fuhao")
        state = _state(
            final_bid_state=FinalBidState(
                rankings=[
                    BidRanking(rank=1, player="2P", bid=600_000, player_verified=True)
                ],
                my_bid=0,
                remaining_bids=5,
                max_bids=5,
                min_bid=600_000,
            )
        )
        prediction = _prediction(
            total=3_000_000, known_min=600_000, known_max=3_500_000
        )
        with patch(
            "zzz_auction.advisor.predict_final_bid_shadow",
            side_effect=RuntimeError("boom"),
        ):
            res = advise_final_bid(state, prediction, state.final_bid_state, econ)
        self.assertEqual(res["action"], "raise")
        self.assertIsNone(res["ppg_shadow"])


if __name__ == "__main__":
    unittest.main()
