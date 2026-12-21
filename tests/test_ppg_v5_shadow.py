from __future__ import annotations

import importlib.util
import io
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from zzz_auction.advisor import advise_clue_auction, advise_clue_buy, build_advice
from zzz_auction.hud_renderer import _build_action
from zzz_auction.models import (
    ClueOffer,
    FinalBidState,
    MatchState,
    PlayerSlot,
    PredictionResult,
)
from zzz_auction.policy import load_venue_economics
from zzz_auction.ppg_policy import (
    PpgEarlyPolicyEngine,
    PpgFinalPolicyEngine,
    encode_auction_card_feats,
)

ROOT = Path(__file__).resolve().parent.parent


def _prediction(total: float = 3_000_000.0) -> PredictionResult:
    return PredictionResult(
        expected_total=total,
        median_total=total,
        p10=total * 0.6,
        p25=total * 0.75,
        p75=total * 1.2,
        p90=total * 1.4,
        known_expected=300_000,
        known_min=200_000,
        known_max=1_000_000,
        unknown_expected=total - 300_000,
        estimated_total_cells=50,
        revealed_cells=10,
        unknown_cells=40,
        recommended_bid_safe=int(round(total * 0.5)),
        recommended_bid_fair=int(round(total * 0.7)),
        simulations=200,
        effective_sample_size=200,
    )


def _buy_offer() -> ClueOffer:
    return ClueOffer(
        card_index=1,
        offer_type="buy",
        quality=3,
        price=50_000,
        target_scope="specific_quality",
        reveal_dims=["quality", "count"],
        raw_text="特定品质数量",
    )


def _auction_offer() -> ClueOffer:
    return ClueOffer(
        card_index=2,
        offer_type="auction",
        quality=4,
        price=100_000,
        current_bid=100_000,
        high_bid=100_000,
        next_bid=250_000,
        target_scope="specific_category",
        reveal_dims=["category", "value"],
        raw_text="特定品类总价值",
    )


def _state(**kwargs) -> MatchState:
    defaults = dict(
        in_auction=True,
        round_num=2,
        phase="线索购买",
        venue="fuhao",
        player_balance=2_000_000,
        players=[
            PlayerSlot(seat=1, character_slug="pelios", is_self=True),
            PlayerSlot(seat=2, character_slug="fioni"),
        ],
        round_offers=[_buy_offer(), _auction_offer()],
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


def _load_analyze_playtest():
    path = ROOT / "playtest" / "analyze_playtest.py"
    spec = importlib.util.spec_from_file_location("analyze_playtest_v5", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PpgFinalAdviceBackfillTests(unittest.TestCase):
    def test_est_value_floor_value_and_raw_debias_ratio_are_exposed(self) -> None:
        econ = load_venue_economics("fuhao")
        pred = _prediction(2_900_000.0)
        advice = PpgFinalPolicyEngine().infer(_state(), pred, econ)
        self.assertIsNotNone(advice)
        assert advice is not None
        self.assertEqual(
            advice.est_value, int(round(pred.expected_total + advice.s2_debias_amount))
        )
        self.assertEqual(advice.floor_value, int(round(pred.known_min)))
        self.assertAlmostEqual(advice.debias_ratio, advice.s2_debias_ratio, places=12)
        payload = advice.to_dict()
        self.assertEqual(payload["est_value"], advice.est_value)
        self.assertEqual(payload["floor_value"], advice.floor_value)
        self.assertEqual(payload["debias_ratio"], round(advice.debias_ratio, 4))


class AnalyzePlaytestCounterfactualTests(unittest.TestCase):
    def test_counterfactual_stats_count_complete_truth_and_list_details(self) -> None:
        mod = _load_analyze_playtest()
        rows = [
            {
                "match_id": "avoid_1",
                "venue": "xingui",
                "ground_truth": {
                    "box_value": 3_000_000,
                    "winner_cost": 3_200_000,
                    "is_complete": True,
                    "player_pnls": {1: 1, 2: -1, 3: 0, 4: 0},
                },
                "final_prediction": {"expected_total": 2_900_000},
                "final_advice": {
                    "final_bid": {
                        "ppg_shadow": {
                            "action": "abandon",
                            "est_value": 2_850_000,
                            "guard_triggered": False,
                            "s2_warning": "",
                        },
                        "last_auction_bid": {"action": "raise"},
                    }
                },
            },
            {
                "match_id": "caught_1",
                "venue": "fuhao",
                "ground_truth": {
                    "box_value": 5_000_000,
                    "winner_cost": 1_000_000,
                    "is_complete": True,
                    "player_pnls": {1: 1, 2: -1, 3: 0, 4: 0},
                },
                "final_prediction": {"expected_total": 4_500_000},
                "last_auction_bid": {"action": "abandon"},
                "final_advice": {
                    "final_bid": {
                        "ppg_shadow": {
                            "action": "raise",
                            "est_value": 4_600_000,
                            "guard_triggered": False,
                            "s2_warning": "",
                        },
                    }
                },
            },
            {
                "match_id": "same_1",
                "venue": "fuhao",
                "ground_truth": {
                    "box_value": 2_000_000,
                    "winner_cost": 1_500_000,
                    "is_complete": True,
                    "player_pnls": {1: 1, 2: -1, 3: 0, 4: 0},
                },
                "final_advice": {
                    "final_bid": {
                        "ppg_shadow": {"action": "raise", "est_value": 2_100_000},
                        "last_auction_bid": {"action": "raise"},
                    }
                },
            },
            {
                "match_id": "partial_1",
                "venue": "fuhao",
                "ground_truth": {
                    "box_value": 2_000_000,
                    "winner_cost": 1_500_000,
                    "is_complete": False,
                },
                "final_advice": {
                    "final_bid": {
                        "ppg_shadow": {"action": "abandon"},
                        "last_auction_bid": {"action": "raise"},
                    }
                },
            },
        ]

        compared, disagreed, avoided, caught = mod._counterfactual_ppg_stats(rows)
        self.assertEqual((compared, disagreed), (3, 2))
        self.assertEqual([item["match_id"] for item in avoided], ["avoid_1"])
        self.assertEqual([item["match_id"] for item in caught], ["caught_1"])
        self.assertEqual(avoided[0]["winner_cost"], 3_200_000)
        self.assertEqual(caught[0]["est_value"], 4_600_000)

        buf = io.StringIO()
        with redirect_stdout(buf):
            mod.summarize(rows)
        out = buf.getvalue()
        self.assertIn(
            "完整真值反事实对比: 3 局 | 动作分歧 2 局 | 避坑 1 局 | 抓漏 1 局",
            out,
        )
        self.assertIn("[避坑] match_id=avoid_1", out)
        self.assertIn("est_value=2,850,000", out)
        self.assertIn("box_value=3,000,000", out)
        self.assertIn("winner_cost=3,200,000", out)
        self.assertIn("[抓漏] match_id=caught_1", out)
        self.assertIn("ppg=raise vs last=abandon", out)
        counterfactual_section = out.split("=== 异常局提示 ===")[0]
        self.assertNotIn("partial_1", counterfactual_section)


class PpgEarlyShadowInferenceTests(unittest.TestCase):
    def test_three_early_heads_run_on_exported_onnx_models(self) -> None:
        econ = load_venue_economics("fuhao")
        state = _state()
        pred = _prediction()
        engine = PpgEarlyPolicyEngine()
        self.assertTrue(engine.available)
        self.assertTrue(engine.buy_available)
        self.assertTrue(engine.auc_available)
        self.assertTrue(engine.snipe_available)

        buy = engine.predict_buy(state, pred, econ)
        auc = engine.predict_auction(state, pred, econ)
        snipe = engine.predict_snipe(state, pred, econ)
        for result, kind in ((buy, "buy"), (auc, "auction"), (snipe, "snipe")):
            self.assertIsNotNone(result)
            assert result is not None
            self.assertEqual(result["kind"], kind)
            self.assertGreaterEqual(result["confidence"], 0.0)
            self.assertLessEqual(result["confidence"], 1.0)
            self.assertIn("PPG影子:", result["note"])
        assert buy is not None and auc is not None and snipe is not None
        self.assertIn(buy["action"], ("buy", "skip"))
        self.assertIn(auc["action"], ("bid", "pass"))
        self.assertIn(snipe["action"], ("snipe", "wait"))
        self.assertIsNone(engine.error)

    def test_missing_variant_models_degrade_gracefully_to_none(self) -> None:
        missing = Path("definitely_missing_ppg_early_model.onnx")
        engine = PpgEarlyPolicyEngine(
            buy_model_path=missing,
            auc_model_path=missing,
            snipe_model_path=missing,
        )
        self.assertFalse(engine.available)
        econ = load_venue_economics("fuhao")
        state = _state()
        pred = _prediction()
        self.assertIsNone(engine.predict_buy(state, pred, econ))
        self.assertIsNone(engine.predict_auction(state, pred, econ))
        self.assertIsNone(engine.predict_snipe(state, pred, econ))

    def test_auction_mask_ignores_other_seat_leader(self) -> None:
        econ = load_venue_economics("fuhao")
        other_leader = _auction_offer().model_copy(
            update={"current_bidder_seat": 2, "leader": "2P"}
        )
        _, mask = encode_auction_card_feats([other_leader], econ, balance=2_000_000)
        self.assertTrue(bool(mask[0, 0]))
        self.assertTrue(bool(mask[0, 1]))

        self_leader = _auction_offer().model_copy(
            update={"current_bidder_seat": 1, "leader": "1P"}
        )
        _, locked_mask = encode_auction_card_feats(
            [self_leader], econ, balance=2_000_000
        )
        self.assertTrue(bool(locked_mask[0, 0]))
        self.assertFalse(bool(locked_mask[0, 1]))


class AdvisorEarlyShadowTests(unittest.TestCase):
    def test_advisor_shadow_fields_are_telemetry_only(self) -> None:
        econ = load_venue_economics("fuhao")
        state = _state()
        pred = _prediction()
        buy_offer = _buy_offer()
        auc_offer = _auction_offer()

        buy = advise_clue_buy(state, pred, [buy_offer])
        auc = advise_clue_auction(state, pred, auc_offer)
        self.assertEqual(buy["ppg_shadow"]["kind"], "buy")
        self.assertEqual(auc["ppg_shadow"]["kind"], "auction")

        built = build_advice(state, pred, econ)
        self.assertEqual(built["clue_buy"]["ppg_shadow"]["kind"], "buy")
        self.assertEqual(built["clue_auction"]["ppg_shadow"]["kind"], "auction")
        self.assertEqual(built["snipe"]["ppg_shadow"]["kind"], "snipe")

        with patch.dict(os.environ, {"ZZZ_PPG_SHADOW_ENABLED": "0"}, clear=False):
            buy_off = advise_clue_buy(state, pred, [buy_offer])
            auc_off = advise_clue_auction(state, pred, auc_offer)
        self.assertIsNone(buy_off["ppg_shadow"])
        self.assertIsNone(auc_off["ppg_shadow"])
        self.assertEqual(buy_off["action"], buy["action"])
        self.assertEqual(buy_off["card_index"], buy["card_index"])
        self.assertEqual(auc_off["action"], auc["action"])
        self.assertEqual(auc_off["max_wtp"], auc["max_wtp"])

    def test_hud_shows_compact_early_shadow_tags(self) -> None:
        _, _, _, buy_tail = _build_action(
            {"in_auction": True, "round_num": 2, "phase": "公共线索"},
            {
                "snipe": {"triggered": False, "early_bid_cost": 250_000},
                "clue_buy": {
                    "action": "buy",
                    "card_index": 1,
                    "reason": "高性价比线索",
                    "net_gain": 120_000,
                    "ppg_shadow": {
                        "kind": "buy",
                        "action": "buy",
                        "card_index": 1,
                        "confidence": 0.68,
                    },
                },
            },
            {"running": True},
        )
        self.assertIn("PPG影子: 买#1 (68%)", buy_tail)
        self.assertIn("提前竞拍成本 25万", buy_tail)

        _, _, _, auc_tail = _build_action(
            {"in_auction": True, "round_num": 3, "phase": "线索拍卖"},
            {
                "clue_auction": {
                    "action": "bid",
                    "card_index": 2,
                    "current_bid": 8_000,
                    "next_bid": 12_000,
                    "max_wtp": 30_000,
                    "reason": "下一手需出 12,000（当前最高 8,000）",
                    "ppg_shadow": {
                        "kind": "auction",
                        "action": "bid",
                        "card_index": 2,
                        "confidence": 0.54,
                    },
                }
            },
            {"running": True},
        )
        self.assertIn("PPG影子: 拍#2 (54%)", auc_tail)

        _, _, snipe_text, snipe_tail = _build_action(
            {"in_auction": True, "round_num": 4, "phase": "抢拍阶段"},
            {
                "snipe": {
                    "triggered": True,
                    "decision": "triggered",
                    "reason": "抢拍已触发 · 即将进入最终拍卖",
                    "ppg_shadow": {
                        "kind": "snipe",
                        "action": "snipe",
                        "confidence": 0.54,
                    },
                }
            },
            {"running": True},
            {"expected_total": 3_000_000, "recommended_bid_fair": 2_600_000},
        )
        self.assertEqual(snipe_text, "抢拍已触发 · 即将进入最终拍卖")
        self.assertIn("PPG影子: 抢拍 (54%)", snipe_tail)
        self.assertNotIn("先观察", f"{snipe_text}{snipe_tail}")

    def test_pocket_topology_prunes_impossible_large_shapes(self) -> None:
        from zzz_auction.catalog import CollectibleCatalog
        from zzz_auction.models import BoardItem
        from zzz_auction.predictor import AuctionPredictor

        catalog = CollectibleCatalog()
        # Checkerboard-like solid blocks leaving only 1x2 / 2x1 / 1x1 pockets (no 3x3, 3x4, 4x3 fits)
        board_items = [
            BoardItem(r0=r, c0=c, r1=r + 1, c1=c + 1, has_outline=True, quality=2)
            for r in (0, 3, 6, 8)
            for c in (0, 3, 6, 9)
        ]
        feasible = AuctionPredictor._feasible_unknown_shapes(board_items, catalog.items)
        self.assertIsNotNone(feasible)
        self.assertNotIn((3, 3), feasible)
        self.assertNotIn((3, 4), feasible)
        self.assertNotIn((4, 3), feasible)
        self.assertIn((1, 2), feasible)

    def test_final_shadow_clamps_est_value_to_floor(self) -> None:
        import numpy as np

        from zzz_auction.models import FinalBidState, MatchState, PredictionResult
        from zzz_auction.policy import load_venue_economics
        from zzz_auction.ppg_policy import PpgFinalPolicyEngine

        class _NegBeliefSession:
            def run(self, _outputs, _feeds):
                logits = np.array([[2.0, 0.1, 0.1, 0.1, 0.1]], dtype=np.float32)
                belief = np.array([[-1.2, 0.3, 0.3, 0.3, 0.0, 0.0, 0.0]], dtype=np.float32)
                return logits, belief

        engine = PpgFinalPolicyEngine(model_path=Path("nonexistent.onnx"))
        engine._session = _NegBeliefSession()
        engine._load_error = None
        state = MatchState(
            venue="xingui",
            in_auction=True,
            round_num=5,
            final_bid_state=FinalBidState(remaining_bids=5),
        )
        pred = PredictionResult(
            expected_total=700_000,
            median_total=700_000,
            p10=500_000,
            p25=600_000,
            p75=900_000,
            p90=1_200_000,
            known_min=450_000,
            known_max=3_000_000,
            known_expected=450_000,
            unknown_expected=250_000,
            estimated_total_cells=80,
            revealed_cells=20,
            unknown_cells=60,
            recommended_bid_safe=500_000,
            recommended_bid_fair=600_000,
            simulations=1000,
            effective_sample_size=500.0,
        )
        adv = engine.infer(state, pred, load_venue_economics("xingui"))
        self.assertIsNotNone(adv)
        self.assertEqual(adv.est_value, 450_000)


if __name__ == "__main__":
    unittest.main()
